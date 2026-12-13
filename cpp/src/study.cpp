#include "mero/study.hpp"

#include "mero/hard_decision.hpp"
#include "mero/rng.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace mero {
namespace {

constexpr auto no_edge = std::numeric_limits<std::uint32_t>::max();
constexpr auto infinity = std::numeric_limits<double>::infinity();

double clip(double value, double bound) {
    return std::min(std::max(value, -bound), bound);
}

// Absolute sweep and shot determine every draw, including after a restore.
// Rejection keeps Fisher-Yates uniform when the range does not divide 2^64.
void permute(std::vector<std::uint32_t>& order, std::uint64_t key, std::uint32_t sweep) {
    std::iota(order.begin(), order.end(), 0u);
    auto stream = mix(key ^ mix(sweep) ^ UINT64_C(0x5343484544554c45));
    for (std::uint64_t n = order.size(); n > 1; --n) {
        const auto threshold = -n % n;
        std::uint64_t draw;
        do {
            stream += UINT64_C(0x9e3779b97f4a7c15);
            draw = mix(stream);
        } while (draw < threshold);
        std::swap(order[n - 1], order[draw % n]);
    }
}

// Nearest of 0, 1/8, 1/4, 1/2 and 3/4. Midpoint ties round up.
double pulse_strength(double numerator, double denominator) {
    if (numerator < 0.0625 * denominator) return 0;
    if (numerator < 0.1875 * denominator) return 0.125;
    if (numerator < 0.375 * denominator) return 0.25;
    if (numerator < 0.625 * denominator) return 0.5;
    return 0.75;
}

}  // namespace

SchedulePlan::SchedulePlan(const Graph& graph, std::vector<std::vector<std::uint32_t>> layers,
                           StudyOrder order)
    : graph_(&graph), layers_(std::move(layers)), order_(order) {
    if (order != StudyOrder::fixed && order != StudyOrder::alternating && order != StudyOrder::random)
        throw std::invalid_argument("invalid study order");
    if (layers_.empty()) return;
    if (layers_.size() > graph.num_checks())
        throw std::invalid_argument("too many layers");
    std::vector<std::uint8_t> seen(graph.num_checks());
    std::vector<std::uint32_t> last(graph.num_variables(), no_edge);
    for (std::size_t k = 0; k < layers_.size(); ++k) {
        if (layers_[k].empty()) throw std::invalid_argument("empty layer");
        for (auto a : layers_[k]) {
            if (a >= seen.size() || seen[a])
                throw std::invalid_argument("check repeated or out of range");
            seen[a] = 1;
            for (auto e = graph.check_offsets()[a]; e < graph.check_offsets()[a + 1]; ++e) {
                auto& previous = last[graph.edge_variables()[e]];
                if (previous == k) throw std::invalid_argument("variable shared within layer");
                previous = static_cast<std::uint32_t>(k);
            }
        }
    }
    if (std::find(seen.begin(), seen.end(), 0) != seen.end())
        throw std::invalid_argument("schedule misses a check");
}

StudyDecoder::StudyDecoder(CsrMatrixView checks, CsrMatrixView observables, const double* prior,
                           PriorFormat format, const StudyOptions& options)
    : graph_(checks, observables), options_(options), prior_(graph_.num_variables()),
      edge_checks_(graph_.num_edges()), next_field_(prior_.size()) {
    options_.parameters.offset.enabled = options_.tilt;
    options_.parameters.validate();
    if (options_.memory < StudyMemory::none || options_.memory > StudyMemory::pulse)
        throw std::invalid_argument("invalid study memory");
    if (!std::isfinite(options.constant) || options.constant < 0 || options.constant >= 1)
        throw std::invalid_argument("constant memory must lie in [0,1)");
    const auto n = prior_.size(), m = graph_.num_checks(), edges = graph_.num_edges();
    if (n && !prior) throw std::invalid_argument("missing prior");
    for (std::size_t i = 0; i < n; ++i) prior_[i] = prior_log_odds(prior[i], format);
    std::size_t max_degree = 0;
    for (std::size_t a = 0; a < m; ++a) {
        const auto first = graph_.check_offsets()[a], last = graph_.check_offsets()[a + 1];
        for (auto e = first; e < last; ++e) edge_checks_[e] = static_cast<std::uint32_t>(a);
        max_degree = std::max(max_degree, static_cast<std::size_t>(last - first));
    }
    signs_.resize(max_degree);
    order_.reserve(m);
    auto& s = state_;
    s.hard.resize(n);
    s.marginal.resize(n);
    s.observables.resize(graph_.num_observables());
    s.syndrome.resize(m);
    s.residual.resize(m);
    s.winner.resize(m);
    s.field.resize(n);
    s.r.resize(edges);
    if (options_.diagnostics) {
        s.active.resize(n);
        s.last_flip.resize(n);
        s.run.resize(m);
    }
    if (options_.memory != StudyMemory::none || options_.tilt) s.common.resize(n);
    if (options_.memory != StudyMemory::none) {
        s.carry.resize(edges);
        s.gamma.resize(n);
    }
    if (options_.memory == StudyMemory::adaptive)
        s.history.emplace(n, options_.parameters.memory);
    if (options_.memory == StudyMemory::track || options_.memory == StudyMemory::pulse) {
        s.mean.resize(n);
        s.amplitude.resize(n);
    }
    if (options_.tilt) s.tilt.emplace(n, options_.parameters.offset);
}

void StudyDecoder::reset(const std::uint8_t* syndrome, std::uint64_t shot_id) {
    const auto m = graph_.num_checks();
    if (m && !syndrome) throw std::invalid_argument("missing syndrome");
    for (std::size_t a = 0; a < m; ++a)
        if (syndrome[a] > 1) throw std::invalid_argument("nonbinary syndrome");

    auto& s = state_;
    s.graph = &graph_;
    s.key = make_shot_key(options_.parameters.rng_seed, shot_id);
    if (m) std::copy_n(syndrome, m, s.syndrome.begin());
    s.residual = s.syndrome;
    s.converged = std::find(s.residual.begin(), s.residual.end(), 1) == s.residual.end();
    s.hist = s.depth = s.iterations = 0;
    s.cost = 0;
    s.min_abs = prior_.empty() ? infinity : *std::min_element(prior_.begin(), prior_.end());
    s.field = s.marginal = prior_;
    std::fill(s.winner.begin(), s.winner.end(), no_edge);
    const auto clear = [](auto& v) { std::fill(v.begin(), v.end(), 0); };
    clear(s.hard);
    clear(s.observables);
    clear(s.active);
    clear(s.last_flip);
    clear(s.run);
    clear(s.r);
    clear(s.common);
    clear(s.carry);
    clear(s.gamma);
    if (s.history) s.history->reset(prior_.data());
    if (s.tilt) s.tilt->reset();
    if (!s.mean.empty()) s.mean = s.amplitude = prior_;
}

DecoderStateSnapshot StudyDecoder::snapshot() const {
    if (!state_.graph) throw std::logic_error("reset before snapshot");
    return state_;
}

void StudyDecoder::restore(const DecoderStateSnapshot& s) {
    if (s.graph != &graph_ || s.hard.size() != state_.hard.size() ||
        s.marginal.size() != state_.marginal.size() || s.active.size() != state_.active.size() ||
        s.run.size() != state_.run.size() || s.observables.size() != state_.observables.size())
        throw std::invalid_argument("invalid or foreign decoder snapshot");
    state_ = s;
}

// Gamma(t) is computed before the sweep but enters only the *next* V2C.
// C2V consumes the preceding common and carry, even for the first row.
void StudyDecoder::prepare_strength(std::uint32_t t) {
    auto& s = state_;
    const auto& memory = options_.parameters.memory;
    if (s.history) s.history->begin_iteration(t);
    if (t <= memory.warmup_iterations) {
        std::fill(s.gamma.begin(), s.gamma.end(), 0.0);
    } else if (options_.memory == StudyMemory::constant) {
        std::fill(s.gamma.begin(), s.gamma.end(), options_.constant);
    } else if (s.history) {
        for (std::size_t i = 0; i < prior_.size(); ++i)
            s.gamma[i] = s.history->strength(t, i, prior_[i]);
    } else {
        for (std::size_t i = 0; i < prior_.size(); ++i) {
            const auto variation = std::max(0.0, s.amplitude[i] - std::abs(s.mean[i]));
            const auto numerator = memory.prior_coefficient * prior_[i] +
                                   memory.oscillation_coefficient * variation;
            const auto denominator = prior_[i] + s.amplitude[i];
            if (!std::isfinite(numerator) || !std::isfinite(denominator))
                throw std::overflow_error("nonfinite study memory");
            s.gamma[i] = options_.memory == StudyMemory::pulse
                             ? pulse_strength(numerator, denominator)
                             : numerator / denominator;
        }
    }
}

template <bool Memory, bool Bias>
void StudyDecoder::sweep(const SchedulePlan& plan, std::uint32_t t) {
    auto& s = state_;
    const auto& params = options_.parameters;
    if constexpr (Memory) prepare_strength(t);
    if (s.tilt) s.tilt->begin_iteration(t, prior_.data(), s.key);
    const double alpha = options_.ramp && t <= 53 ? 1.0 - std::ldexp(1.0, -static_cast<int>(t)) : 1;
    const auto* offsets = graph_.check_offsets().data();
    const auto* variables = graph_.edge_variables().data();
    const auto* input = s.field.data();
    const bool flooding = plan.layers_.empty();
    if (flooding) next_field_ = s.field;
    auto* output = flooding ? next_field_.data() : s.field.data();

    // Horizontal delta updates. Within a layer the validated rows commute.
    // Flooding writes into a distinct field until all rows are complete.
    const auto update = [&](std::uint32_t a) {
        const auto first = offsets[a], last = offsets[a + 1];
        if (first == last) return;
        double low = infinity, second = infinity;
        bool negative = s.syndrome[a] != 0;
        auto winner = first;
        for (auto e = first; e < last; ++e) {
            const auto i = variables[e];
            double x = input[i] - s.r[e];
            if constexpr (Bias) x += s.common[i];
            if constexpr (Memory) {
                x -= params.memory.destination_history_weight * s.carry[e];
                s.carry[e] = s.gamma[i] * (s.r[e] + s.carry[e]);
            }
            const bool sign = std::signbit(x);
            signs_[e - first] = sign;
            negative ^= sign;
            const auto magnitude = std::min(std::abs(x), params.llr_clip);
            if (magnitude < low) {
                second = low;
                low = magnitude;
                winner = e;
            } else if (magnitude < second) {
                second = magnitude;
            }
        }
        if (last - first == 1) second = params.llr_clip;
        const auto previous = s.winner[a];
        const bool changed = previous != winner;
        s.hist += changed && previous != no_edge && s.residual[a];
        if (options_.diagnostics) s.run[a] = changed ? 1 : s.run[a] + 1;
        s.winner[a] = static_cast<std::uint32_t>(winner);

        low *= alpha;
        second *= alpha;
        for (auto e = first; e < last; ++e) {
            const auto magnitude = e == winner ? second : low;
            const auto message = (negative != signs_[e - first]) ? -magnitude : magnitude;
            output[variables[e]] += message - s.r[e];
            s.r[e] = message;
        }
    };

    if (flooding) {
        for (std::size_t a = 0; a < graph_.num_checks(); ++a) update(static_cast<std::uint32_t>(a));
        s.field.swap(next_field_);
    } else {
        const auto k = plan.layers_.size();
        const bool random = plan.order_ == StudyOrder::random;
        const bool reverse = plan.order_ == StudyOrder::alternating && t % 2 == 0;
        if (random) {
            order_.resize(k);
            permute(order_, s.key, t);
        }
        for (std::size_t j = 0; j < k; ++j) {
            const auto layer = random ? order_[j] : (reverse ? k - 1 - j : j);
            for (auto a : plan.layers_[layer]) update(a);
        }
    }
    finish_sweep(t);
    s.depth += plan.depth();
}

void StudyDecoder::finish_sweep(std::uint32_t t) {
    auto& s = state_;
    const auto* offsets = graph_.variable_offsets().data();
    const auto* edges = graph_.variable_edges().data();
    for (std::size_t i = 0; i < prior_.size(); ++i) {
        const double b = s.tilt ? s.tilt->value(i) : 0.0;
        const double raw = s.field[i] + b;
        if (!std::isfinite(raw)) throw std::overflow_error("nonfinite study field");
        const auto r = clip(raw, options_.parameters.llr_clip);
        if (!s.common.empty()) {
            const double memory = s.gamma.empty() ? 0.0 : s.gamma[i] * (s.marginal[i] - prior_[i]);
            s.common[i] = b + memory;
            if (!std::isfinite(s.common[i])) throw std::overflow_error("nonfinite study bias");
        }
        s.marginal[i] = r;
        if (s.history) s.history->record(i, r);
        if (!s.mean.empty()) {
            s.mean[i] += 0.25 * (r - s.mean[i]);
            s.amplitude[i] += 0.25 * (std::abs(r) - s.amplitude[i]);
        }
        const auto bit = hard_bit(r);
        if (s.hard[i] != bit) {
            s.hard[i] = bit;
            if (options_.diagnostics) s.last_flip[i] = t;
            for (auto j = offsets[i]; j < offsets[i + 1]; ++j)
                s.residual[edge_checks_[edges[j]]] ^= 1;
        }
    }
    if (s.tilt && t >= options_.parameters.offset.first_iteration - options_.parameters.offset.window)
        record_offsets();
    s.converged = std::find(s.residual.begin(), s.residual.end(), 1) == s.residual.end();
    s.iterations = t;
}

void StudyDecoder::record_offsets() {
    auto& s = state_;
    const auto& params = options_.parameters;
    for (std::size_t i = 0; i < prior_.size(); ++i) {
        auto positive = std::max(0.0, s.marginal[i]);
        auto negative = std::max(0.0, -s.marginal[i]);
        for (auto j = graph_.variable_offsets()[i]; j < graph_.variable_offsets()[i + 1]; ++j) {
            const auto e = graph_.variable_edges()[j];
            double v = (s.field[i] - s.r[e]) + s.common[i];
            if (!s.carry.empty()) v -= params.memory.destination_history_weight * s.carry[e];
            v = clip(v, params.llr_clip);
            positive = std::max(positive, v);
            negative = std::max(negative, -v);
        }
        s.tilt->record(i, s.marginal[i], positive, negative);
    }
}

void StudyDecoder::run(const SchedulePlan& plan, std::uint32_t sweeps, bool stop_on_valid) {
    auto& s = state_;
    if (!s.graph) throw std::logic_error("reset before running");
    if (plan.graph_ != &graph_) throw std::invalid_argument("foreign schedule plan");
    if (sweeps > UINT32_MAX - s.iterations) throw std::overflow_error("sweep counter overflow");
    for (std::uint32_t i = 0; i < sweeps && !(stop_on_valid && s.converged); ++i) {
        const auto t = s.iterations + 1;
        if (options_.memory != StudyMemory::none) sweep<true, true>(plan, t);
        else if (options_.tilt) sweep<false, true>(plan, t);
        else sweep<false, false>(plan, t);
    }
    s.cost = correction_weight(prior_.data(), s.hard.data(), prior_.size());
    s.min_abs = infinity;
    for (double r : s.marginal) s.min_abs = std::min(s.min_abs, std::abs(r));
    multiply_gf2(graph_.observable_offsets().data(), graph_.observable_variables().data(),
                 graph_.num_observables(), s.hard.data(), s.observables.data());
    // Compare only pairs of adjacent decisions inside the most recent 64.
    if (options_.diagnostics) {
        const auto first = s.iterations > 64 ? s.iterations - 63 : 1u;
        for (std::size_t i = 0; i < s.active.size(); ++i) s.active[i] = s.last_flip[i] > first;
    }
}

}  // namespace mero
