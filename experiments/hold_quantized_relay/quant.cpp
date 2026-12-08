#include "mero/graph.hpp"
#include "mero/hard_decision.hpp"
#include "relay_rng.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace {

using Edge = std::int8_t;
using Marginal = std::int16_t;
using Wide = std::int32_t;
using Count = std::uint64_t;

constexpr unsigned initial_limit = 80;
constexpr unsigned later_limit = 60;
constexpr unsigned later_legs = 300;
constexpr std::size_t levels = 127;
constexpr std::array<Wide, 17> marginal_edges{
    0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768
};

struct Quantization {
    int bits;
    int scale_factor;
    int fraction;
};

constexpr std::array<Quantization, 10> arms{{
    {3, 1, 6}, {3, 2, 6}, {4, 1, 6}, {4, 2, 6}, {5, 1, 6},
    {5, 2, 6}, {6, 1, 6}, {6, 2, 6}, {4, 1, 3}, {5, 1, 3}
}};

Wide clamp_edge(Wide value, Wide maximum) noexcept {
    return std::min(maximum, std::max(-maximum, value));
}

Wide signed_shift(Wide product, unsigned fractions) noexcept {
    // The validated 16-bit marginal contract bounds products to less than 2^22.
    const auto sign = product < 0;
    const auto magnitude = static_cast<std::uint32_t>(sign ? -product : product);
    const auto biased = magnitude + (std::uint32_t{1} << (fractions - 1));
    const auto rounded = static_cast<Wide>(biased >> fractions);
    return sign ? -rounded : rounded;
}

Wide quantize(double value, double delta, Wide limit) {
    if (!std::isfinite(value) || !std::isfinite(delta) || delta <= 0 || limit <= 0) {
        throw std::invalid_argument("invalid symmetric quantizer argument");
    }
    const auto rounded = std::round(value / delta);
    return static_cast<Wide>(std::max(-static_cast<double>(limit),
        std::min(static_cast<double>(limit), rounded)));
}

unsigned signed_width(Wide magnitude) {
    unsigned bits = 1;
    for (auto bound = static_cast<std::uint32_t>(magnitude); bound; bound >>= 1) {
        ++bits;
    }
    return bits;
}

mero::Graph make_graph(
    const py::array_t<std::int64_t, py::array::c_style>& ptr,
    const py::array_t<std::int64_t, py::array::c_style>& indices,
    std::size_t variables) {
    if (ptr.ndim() != 1 || ptr.size() < 2 || indices.ndim() != 1 || !variables) {
        throw std::invalid_argument("expected a nonempty CSR graph");
    }
    const auto rows = static_cast<Count>(ptr.size() - 1);
    const auto edges = static_cast<Count>(indices.size());
    const auto max_u32 = std::numeric_limits<std::uint32_t>::max();
    if (rows > max_u32 || edges > max_u32 || variables > max_u32) {
        throw std::invalid_argument("graph dimensions exceed uint32");
    }
    std::vector<Count> offsets(ptr.size());
    std::vector<std::uint32_t> columns(indices.size());
    for (py::ssize_t i = 0; i < ptr.size(); ++i) {
        const auto value = *ptr.data(i);
        if (value < 0 || static_cast<Count>(value) > edges) {
            throw std::invalid_argument("invalid CSR offset");
        }
        offsets[i] = static_cast<Count>(value);
    }
    for (py::ssize_t i = 0; i < indices.size(); ++i) {
        const auto value = *indices.data(i);
        if (value < 0 || static_cast<Count>(value) >= variables) {
            throw std::invalid_argument("invalid CSR column index");
        }
        columns[i] = static_cast<std::uint32_t>(value);
    }
    const Count empty = 0;
    return mero::Graph({rows, variables, offsets.data(), columns.data(), edges},
                       {0, variables, &empty, nullptr, 0});
}

struct Format {
    Quantization q{};
    double delta = 0;
    Wide maximum = 0;
    Wide gamma_max_abs = 0;
    Wide marginal_bound = 0;
    std::size_t prior_count = 0;
    std::size_t prior_shared = 0;
    std::size_t prior_unique = 0;
    double prior_abs_error_sum = 0;
    double prior_error_max = 0;
    std::array<Count, levels> prior_levels{};
    std::vector<Edge> prior;

    Format() = default;
    Format(Quantization scheme, double a0, const std::vector<double>& original, std::size_t degree)
        : q(scheme),
          delta(a0 * q.scale_factor / (1 << q.bits)),
          maximum((1 << q.bits) - 1),
          gamma_max_abs(static_cast<Wide>(std::round(0.66 * (1 << q.fraction)))),
          prior_count(original.size()),
          prior(original.size()) {
        const auto scale = Count{1} << q.fraction;
        const auto denominator = 2 * (scale - gamma_max_abs);
        const auto numerator = (2 * static_cast<Count>(degree) * maximum + 1) * scale;
        const auto bound = maximum + (numerator + denominator - 1) / denominator;
        if (bound > static_cast<Count>(std::numeric_limits<Marginal>::max())) {
            throw std::invalid_argument("graph requires more than 16-bit marginal storage");
        }
        marginal_bound = static_cast<Wide>(bound);
        for (std::size_t i = 0; i < original.size(); ++i) {
            const auto value = quantize(original[i], delta, maximum);
            prior[i] = static_cast<Edge>(value);
            ++prior_levels[value + maximum];
            const double error = std::abs(original[i] - delta * value);
            prior_abs_error_sum += error;
            prior_error_max = std::max(prior_error_max, error);
        }
        for (auto frequency : prior_levels) {
            prior_unique += frequency > 0;
            if (frequency > 1) prior_shared += frequency;
        }
    }

    py::list occupied_prior_counts() const {
        py::list result;
        for (int i = 0; i <= 2 * maximum; ++i) result.append(prior_levels[i]);
        return result;
    }
};

struct Stats {
    Count executed = 0, logical = 0, skipped = 0, cycle_period = 0, cyclic_legs = 0;
    Count v2c_samples = 0, v2c_zero = 0, v2c_at_limit = 0, v2c_clipped = 0;
    Count c2v_samples = 0, c2v_zero = 0, c2v_at_limit = 0;
    Count marginal_samples = 0, marginal_zero = 0, check_rows = 0, check_rows_with_tied_minimum = 0;
    Count memory_products = 0, memory_products_nonzero = 0, memory_rounded_to_zero = 0;
    Count peak_marginal_magnitude = 0, round_abs_error_scaled_sum = 0;
    std::array<Count, levels> v_levels{}, c_levels{};
    std::array<Count, marginal_edges.size()> marginal_magnitude_counts{};
};

struct StateTrace {
    std::vector<Edge> v, c;
    std::vector<Marginal> marginal, bias;
    std::vector<Edge> gamma;
    unsigned sweep = 0;
    unsigned leg = 0;
    bool converged = false;
};

struct ProbeSweep {
    unsigned sweep;
    unsigned leg;
    std::size_t zero_marginals;
    Wide maximum_marginal;
    double mean_abs_marginal;
    unsigned cycle_period;
};

class Decoder {
public:
    Decoder(const py::array_t<std::int64_t, py::array::c_style>& row_ptr,
            const py::array_t<std::int64_t, py::array::c_style>& columns,
            const py::array_t<double, py::array::c_style>& llr,
            unsigned initial, unsigned subsequent, unsigned relays)
        : graph_(make_graph(row_ptr, columns, require_priors(llr))),
          initial_(initial), subsequent_(subsequent), relays_(relays),
          v_(graph_.num_edges()), c_(graph_.num_edges()), marginal_(graph_.num_variables()),
          anchor_v_(v_.size()), anchor_marginal_(marginal_.size()),
          hard_(marginal_.size()), initial_hard_(marginal_.size()) {
        if (!initial || !subsequent || initial > initial_limit || subsequent > later_limit
            || relays > later_legs) {
            throw std::invalid_argument("Relay schedule exceeds the configured benchmark");
        }
        const std::vector<double> priors(llr.data(), llr.data() + llr.size());
        std::vector<double> ordered = priors;
        if (!std::all_of(ordered.begin(), ordered.end(), [](double x) { return std::isfinite(x); })) {
            throw std::invalid_argument("nonfinite input LLR");
        }
        std::sort(ordered.begin(), ordered.end());
        min_llr_ = ordered.front();
        max_llr_ = ordered.back();
        const auto max_abs = std::max(std::abs(min_llr_), std::abs(max_llr_));
        for (std::size_t i = 0; i < prior_percentiles_.size(); ++i) {
            constexpr std::array<double, 3> percentiles{0.1, 0.5, 0.9};
            prior_percentiles_[i] = ordered[static_cast<std::size_t>(percentiles[i] * (ordered.size() - 1))];
        }
        while (a0_ < (8.0 / 7.0) * max_abs && std::isfinite(a0_ * 2)) a0_ *= 2;
        if (a0_ < (8.0 / 7.0) * max_abs || !std::isfinite(a0_ * 2)) {
            throw std::invalid_argument("requested LLR full scale is not representable");
        }
        for (std::size_t i = 0; i < arms.size(); ++i) {
            formats_[i] = Format(arms[i], a0_, priors, graph_.max_variable_degree());
        }
        const auto tape = bench_relay::make_gamma_tape(priors.size(), relays_);
        const auto entries = (static_cast<std::size_t>(relays_) + 1) * priors.size();
        if (tape.size() != entries) throw std::logic_error("invalid Relay memory tape size");
        gamma6_.reserve(entries);
        gamma3_.reserve(entries);
        for (double g : tape) {
            gamma6_.push_back(static_cast<Edge>(std::round(g * 64)));
            gamma3_.push_back(static_cast<Edge>(std::round(g * 8)));
        }
    }

    py::dict format(unsigned arm) const {
        const auto& f = get_format(arm);
        return stats_dict(f, Stats{}, false, true);
    }

    py::tuple decode(const py::array_t<std::uint8_t, py::array::c_style>& syndrome,
                     unsigned arm, bool diagnostics, bool timing) {
        validate_syndrome(syndrome);
        const auto& f = get_format(arm);
        Stats stats;
        bool success;
        py::array_t<std::uint8_t> correction(hard_.size());
        auto* const output = correction.mutable_data();
        const auto* const target = syndrome.data();
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> guard(mutex_);
            success = diagnostics ? run<true>(target, f, stats, !timing, nullptr, nullptr, 0)
                                  : run<false>(target, f, stats, !timing, nullptr, nullptr, 0);
            const auto& final = success ? hard_ : initial_hard_;
            std::copy(final.begin(), final.end(), output);
        }
        return py::make_tuple(correction, success, stats.logical, stats_dict(f, stats, diagnostics, false));
    }

    py::list trace(const py::array_t<std::uint8_t, py::array::c_style>& syndrome, unsigned arm) {
        validate_syndrome(syndrome);
        const auto& f = get_format(arm);
        if (graph_.num_edges() > 128 || initial_ + relays_ * subsequent_ > 512) {
            throw std::invalid_argument("forced full trajectory is limited to small test graphs");
        }
        Stats stats;
        std::vector<StateTrace> records;
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> guard(mutex_);
            run<false>(syndrome.data(), f, stats, false, &records, nullptr, 0);
        }
        py::list result;
        for (const auto& row : records) {
            py::dict record;
            record["v2c"] = row.v;
            record["c2v"] = row.c;
            record["marginal"] = row.marginal;
            record["bias"] = row.bias;
            record["gamma"] = row.gamma;
            record["sweep"] = row.sweep;
            record["leg"] = row.leg;
            record["converged"] = row.converged;
            result.append(std::move(record));
        }
        return result;
    }

    py::list probe(const py::array_t<std::uint8_t, py::array::c_style>& syndrome, unsigned arm,
                   unsigned sweep_limit) {
        validate_syndrome(syndrome);
        const auto& f = get_format(arm);
        if (!sweep_limit || sweep_limit > 256) {
            throw std::invalid_argument("aggregate diagnostic trace must have 1–256 sweeps");
        }
        Stats stats;
        std::vector<ProbeSweep> records;
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> guard(mutex_);
            run<false>(syndrome.data(), f, stats, false, nullptr, &records, sweep_limit);
        }
        py::list result;
        for (const auto& row : records) {
            py::dict entry;
            entry["sweep"] = row.sweep;
            entry["leg"] = row.leg;
            entry["marginal_zero"] = row.zero_marginals;
            entry["max_abs_marginal"] = row.maximum_marginal;
            entry["mean_abs_marginal"] = row.mean_abs_marginal;
            entry["cycle_period"] = row.cycle_period;
            result.append(std::move(entry));
        }
        return result;
    }

private:
    static std::size_t require_priors(const py::array_t<double, py::array::c_style>& llr) {
        if (llr.ndim() != 1 || !llr.size()) throw std::invalid_argument("expected one LLR per variable");
        return static_cast<std::size_t>(llr.size());
    }

    void validate_syndrome(const py::array_t<std::uint8_t, py::array::c_style>& syndrome) const {
        if (syndrome.ndim() != 1 ||
            static_cast<std::size_t>(syndrome.size()) != graph_.num_checks() ||
            !std::all_of(syndrome.data(), syndrome.data() + syndrome.size(),
                         [](std::uint8_t value) { return value <= 1; })) {
            throw std::invalid_argument("syndrome must contain one bit per check");
        }
    }

    const Format& get_format(unsigned arm) const {
        if (arm >= formats_.size()) throw std::invalid_argument("unknown quantized Relay arm");
        return formats_[arm];
    }

    py::dict stats_dict(const Format& f, const Stats& s, bool detail, bool only_format) const;
    void reset(const Format& f);
    template <bool measure> void check_pass(const std::uint8_t* syndrome, Wide limit, Stats& stats);
    template <bool measure> void variable_pass(const Format& f, const Edge* gamma,
                                              Stats& stats, Marginal* trace_bias);
    template <bool measure> bool run(const std::uint8_t* syndrome, const Format& f, Stats& stats,
                                     bool cycle_skip, std::vector<StateTrace>* trace,
                                     std::vector<ProbeSweep>* probe, unsigned probe_limit);

    mero::Graph graph_;
    unsigned initial_, subsequent_, relays_;
    double a0_ = 16, min_llr_ = 0, max_llr_ = 0;
    std::array<double, 3> prior_percentiles_{};
    std::array<Format, arms.size()> formats_;
    std::vector<Edge> gamma6_, gamma3_, v_, c_;
    std::vector<Marginal> marginal_;
    std::vector<Edge> anchor_v_;
    std::vector<Marginal> anchor_marginal_;
    std::vector<std::uint8_t> hard_, initial_hard_;
    std::mutex mutex_;
};

void Decoder::reset(const Format& f) {
    const auto& variables = graph_.edge_variables();
    std::fill(c_.begin(), c_.end(), Edge{0});
    for (std::size_t e = 0; e < v_.size(); ++e) v_[e] = f.prior[variables[e]];
}

template <bool measure>
void Decoder::check_pass(const std::uint8_t* syndrome, Wide limit, Stats& stats) {
    const auto& offsets = graph_.check_offsets();
    for (std::size_t row = 0; row < graph_.num_checks(); ++row) {
        auto first = limit, second = limit;
        auto negative = static_cast<bool>(syndrome[row]);
        const auto start = offsets[row], stop = offsets[row + 1];
        for (auto e = start; e < stop; ++e) {
            const auto message = static_cast<Wide>(v_[e]);
            negative ^= message < 0;  // Zero has positive check-message sign.
            const auto absolute = std::abs(message);
            const auto is_first = absolute < first;
            const auto other = is_first ? first : absolute;
            first = is_first ? absolute : first;
            second = std::min(second, other);
        }
        if constexpr (measure) {
            ++stats.check_rows;
            stats.check_rows_with_tied_minimum += stop - start > 1 && first == second;
        }
        for (auto e = start; e < stop; ++e) {
            const auto message = static_cast<Wide>(v_[e]);
            const auto absolute = std::abs(message) == first ? second : first;
            const auto output = negative != (message < 0) ? -absolute : absolute;
            c_[e] = static_cast<Edge>(output);
            if constexpr (measure) {
                ++stats.c2v_samples;
                stats.c2v_zero += output == 0;
                stats.c2v_at_limit += absolute == limit;
                ++stats.c_levels[output + limit];
            }
        }
    }
}

template <bool measure>
void Decoder::variable_pass(const Format& f, const Edge* gamma, Stats& stats, Marginal* trace_bias) {
    const auto& offsets = graph_.variable_offsets();
    const auto& edges = graph_.variable_edges();
    const auto limit = f.maximum;
    for (std::size_t variable = 0; variable < marginal_.size(); ++variable) {
        const auto start = offsets[variable], stop = offsets[variable + 1];
        Wide incoming = 0;
        for (auto p = start; p < stop; ++p) incoming += c_[edges[p]];
        const auto prior = static_cast<Wide>(f.prior[variable]);
        const auto difference = static_cast<Wide>(marginal_[variable]) - prior;
        const auto product = static_cast<Wide>(gamma[variable]) * difference;
        const auto bias = signed_shift(product, f.q.fraction);
        const auto value = prior + incoming + bias;
        // The checked graph-specific invariant keeps this magnitude in int16_t:
        // |R-L| <= d_max*M + g_max*previous_bound + 0.5.
        marginal_[variable] = static_cast<Marginal>(value);
        hard_[variable] = value <= 0;
        if (trace_bias) trace_bias[variable] = static_cast<Marginal>(bias);
        if constexpr (measure) {
            if (std::abs(value) > f.marginal_bound) {
                throw std::overflow_error("proved integer marginal bound violated");
            }
            ++stats.marginal_samples;
            stats.marginal_zero += value == 0;
            ++stats.memory_products;
            stats.memory_products_nonzero += product != 0;
            stats.memory_rounded_to_zero += product != 0 && bias == 0;
            stats.round_abs_error_scaled_sum += std::abs(product - bias * (1 << f.q.fraction));
            const auto magnitude = std::abs(value);
            stats.peak_marginal_magnitude = std::max(stats.peak_marginal_magnitude,
                                                    static_cast<Count>(magnitude));
            const auto at = std::lower_bound(marginal_edges.begin(), marginal_edges.end(), magnitude);
            ++stats.marginal_magnitude_counts[at - marginal_edges.begin()];
        }
        for (auto p = start; p < stop; ++p) {
            const auto e = edges[p];
            const auto before = value - c_[e];
            const auto output = clamp_edge(before, limit);
            v_[e] = static_cast<Edge>(output);
            if constexpr (measure) {
                ++stats.v2c_samples;
                stats.v2c_zero += output == 0;
                stats.v2c_at_limit += std::abs(output) == limit;
                stats.v2c_clipped += output != before;
                ++stats.v_levels[output + limit];
            }
        }
    }
}

template <bool measure>
bool Decoder::run(const std::uint8_t* syndrome, const Format& f, Stats& stats, bool cycle_skip,
                  std::vector<StateTrace>* trace, std::vector<ProbeSweep>* probe, unsigned probe_limit) {
    const auto* gamma_tape = (f.q.fraction == 6 ? gamma6_ : gamma3_).data();
    std::copy(f.prior.begin(), f.prior.end(), marginal_.begin());
    bool valid = false;
    std::vector<Marginal> trace_bias(trace ? marginal_.size() : 0);
    const bool track_cycle = !trace && (cycle_skip || measure || probe);
    for (unsigned leg = 0; leg <= relays_; ++leg) {
        const auto* gamma = gamma_tape + leg * marginal_.size();
        const auto limit = leg ? subsequent_ : initial_;
        reset(f);
        unsigned checkpoint_span = 1;
        unsigned anchor_step = 0;
        unsigned period = 0;
        if (track_cycle) {
            std::copy(v_.begin(), v_.end(), anchor_v_.begin());
            std::copy(marginal_.begin(), marginal_.end(), anchor_marginal_.begin());
        }
        for (unsigned sweep = 1; sweep <= limit; ++sweep) {
            check_pass<measure>(syndrome, f.maximum, stats);
            variable_pass<measure>(f, gamma, stats, trace ? trace_bias.data() : nullptr);
            valid = mero::syndrome_matches(graph_, hard_.data(), syndrome);
            ++stats.executed;
            ++stats.logical;
            if (!valid && track_cycle && !period) {
                const auto distance = sweep - anchor_step;
                // A prior+gamma-fixed leg is a deterministic transition on
                // (V2C, marginal). C2V is fully overwritten on each sweep.
                // Match complete state, including wide marginals, before
                // skipping only whole periods containing no viable stop.
                if (std::equal(v_.begin(), v_.end(), anchor_v_.begin()) &&
                    std::equal(marginal_.begin(), marginal_.end(), anchor_marginal_.begin())) {
                    period = distance;
                    ++stats.cyclic_legs;
                    if (!stats.cycle_period) stats.cycle_period = period;
                    if (cycle_skip && !measure && !probe) {
                        const auto advance = ((limit - sweep) / period) * period;
                        stats.skipped += advance;
                        stats.logical += advance;
                        sweep += advance;
                    }
                } else if (distance == checkpoint_span) {
                    std::copy(v_.begin(), v_.end(), anchor_v_.begin());
                    std::copy(marginal_.begin(), marginal_.end(), anchor_marginal_.begin());
                    anchor_step = sweep;
                    checkpoint_span *= 2;
                }
            }
            if (trace) {
                trace->push_back({v_, c_, marginal_, trace_bias,
                                  std::vector<Edge>(gamma, gamma + marginal_.size()),
                                  static_cast<unsigned>(stats.logical), leg, valid});
            }
            if (probe) {
                std::size_t zeros = 0;
                Wide maximum = 0;
                Count total = 0;
                for (const auto value : marginal_) {
                    const auto magnitude = std::abs(static_cast<Wide>(value));
                    zeros += magnitude == 0;
                    total += magnitude;
                    maximum = std::max(maximum, magnitude);
                }
                probe->push_back({static_cast<unsigned>(stats.logical), leg, zeros, maximum,
                                  static_cast<double>(total) / marginal_.size(), period});
                if (stats.logical == probe_limit) return valid;
            }
            if (valid && !trace) return true;
        }
        if (!leg) initial_hard_ = hard_;
    }
    return valid;
}

py::dict Decoder::stats_dict(const Format& f, const Stats& s, bool detail, bool only_format) const {
    py::dict info;
    const auto n = static_cast<Count>(graph_.num_variables());
    const auto e = static_cast<Count>(graph_.num_edges());
    // Count LLR-kernel arithmetic, excluding graph indexing, minima setup,
    // parity, sign selection, rejected stops, diagnostics and leg resets.
    const auto additions = 2 * e + 4 * n;
    const auto comparisons = 7 * e + 2 * n;
    if (only_format) {
        info["magnitude_bits"] = f.q.bits;
        info["edge_bits"] = f.q.bits + 1;
        info["edge_storage_bits"] = 8;
        info["a0"] = a0_;
        info["nominal_scale"] = a0_ * f.q.scale_factor;
        info["delta"] = f.delta;
        info["max_representable_llr"] = f.maximum * f.delta;
        info["max_edge_level"] = f.maximum;
        info["gamma_fractional_bits"] = f.q.fraction;
        info["gamma_bits"] = signed_width(f.gamma_max_abs);
        info["gamma_storage_bits"] = 8;
        info["gamma_max_abs_integer"] = f.gamma_max_abs;
        info["prior_bits"] = f.q.bits + 1;
        info["prior_storage_bits"] = 8;
        info["marginal_bits"] = signed_width(f.marginal_bound);
        info["marginal_storage_bits"] = 16;
        info["arithmetic_bits"] = 32;
        info["max_variable_degree"] = graph_.max_variable_degree();
        info["marginal_bound"] = f.marginal_bound;
        info["prior_quantized_unique"] = f.prior_unique;
        info["prior_shared_count"] = f.prior_shared;
        info["prior_count"] = f.prior_count;
        info["prior_mae"] = f.prior_abs_error_sum / f.prior_count;
        info["prior_max_abs_error"] = f.prior_error_max;
        info["prior_min_llr"] = min_llr_;
        info["prior_max_llr"] = max_llr_;
        info["prior_percentiles_10_50_90"] = prior_percentiles_;
        info["prior_level_counts"] = f.occupied_prior_counts();
        info["integer_additions_per_sweep"] = additions;
        info["integer_comparisons_per_sweep"] = comparisons;
        info["integer_multiplications_per_sweep"] = n;
        info["integer_shifts_per_sweep"] = n;
        info["integer_work_scope"] =
            "Min-sum sign comparisons, min/second-min and exclusion comparisons, clipping bounds, "
            "hard decision and rounding sign tests; LLR sum/difference/addition, gamma products "
            "and one rounded shift per variable; graph access, parity, randomization and "
            "diagnostics excluded";
        return info;
    }
    info["logical_sweeps"] = s.logical;
    info["executed_sweeps"] = s.executed;
    info["skipped_sweeps"] = s.skipped;
    info["cycle_seen"] = static_cast<unsigned>(s.cycle_period > 0);
    info["cycle_period"] = s.cycle_period;
    info["cyclic_legs"] = s.cyclic_legs;
    info["integer_additions"] = additions * s.executed;
    info["integer_comparisons"] = comparisons * s.executed;
    info["integer_multiplications"] = n * s.executed;
    info["integer_shifts"] = n * s.executed;
    if (!detail) return info;
    info["v2c_samples"] = s.v2c_samples;
    info["v2c_zero"] = s.v2c_zero;
    info["v2c_at_limit"] = s.v2c_at_limit;
    info["v2c_clipped"] = s.v2c_clipped;
    info["c2v_samples"] = s.c2v_samples;
    info["c2v_zero"] = s.c2v_zero;
    info["c2v_at_limit"] = s.c2v_at_limit;
    info["marginal_samples"] = s.marginal_samples;
    info["marginal_zero"] = s.marginal_zero;
    info["peak_marginal_magnitude"] = s.peak_marginal_magnitude;
    info["memory_products"] = s.memory_products;
    info["memory_products_nonzero"] = s.memory_products_nonzero;
    info["memory_rounded_to_zero"] = s.memory_rounded_to_zero;
    info["memory_round_abs_error_units_sum"] =
        static_cast<double>(s.round_abs_error_scaled_sum) / (1 << f.q.fraction);
    info["check_rows"] = s.check_rows;
    info["check_rows_with_tied_minimum"] = s.check_rows_with_tied_minimum;
    info["overflow_violations"] = 0;
    info["accumulator_bound_violations"] = 0;
    info["marginal_magnitude_edges"] = marginal_edges;
    info["marginal_magnitude_counts"] = s.marginal_magnitude_counts;
    info["v2c_level_counts"] = std::vector<Count>(s.v_levels.begin(), s.v_levels.begin() + 2 * f.maximum + 1);
    info["c2v_level_counts"] = std::vector<Count>(s.c_levels.begin(), s.c_levels.begin() + 2 * f.maximum + 1);
    return info;
}

Wide validated_shift(Wide product, unsigned fractions) {
    if (!fractions || fractions > 30 || product == std::numeric_limits<Wide>::min()) {
        throw std::invalid_argument("signed shift arguments exceed the rounded arithmetic contract");
    }
    return signed_shift(product, fractions);
}

}

PYBIND11_MODULE(_quantized_relay, module) {
    module.doc() = "Matched BB144 fixed-point Relay-BP research backend";
    py::class_<Decoder>(module, "Decoder")
        .def(py::init<const py::array_t<std::int64_t, py::array::c_style>&,
                      const py::array_t<std::int64_t, py::array::c_style>&,
                      const py::array_t<double, py::array::c_style>&, unsigned, unsigned, unsigned>(),
             py::arg("h_indptr"), py::arg("h_indices"), py::arg("llr"),
             py::arg("initial") = initial_limit, py::arg("subsequent") = later_limit,
             py::arg("relays") = later_legs)
        .def("decode", &Decoder::decode, py::arg("syndrome"), py::arg("arm"),
             py::arg("diagnostics") = false, py::arg("timing") = false)
        .def("trace", &Decoder::trace, py::arg("syndrome"), py::arg("arm"))
        .def("probe", &Decoder::probe, py::arg("syndrome"), py::arg("arm"), py::arg("sweep_limit") = 160)
        .def("format", &Decoder::format, py::arg("arm"));
    module.def("quantize", &quantize);
    module.def("round_shift", &validated_shift);
}
