#include "integer_relay_bp/decoder.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>

namespace integer_relay_bp {
namespace {

using Bit = std::uint8_t;
using Message = std::int8_t;

std::uint64_t mix(std::uint64_t x) noexcept {
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

std::uint32_t uniform(std::uint64_t shot_key, unsigned leg, unsigned variable) noexcept {
    const auto key = shot_key ^ mix(leg + UINT64_C(0xd1b54a32d192ed03)) ^
                     mix(variable + UINT64_C(0x8cb92ba72f3d8dd7));
    return static_cast<std::uint32_t>(mix(key) >> 32);
}

constexpr std::uint64_t uniform_denominator = UINT64_C(1) << 32;

unsigned mode(const Options& options, std::uint32_t draw) noexcept {
    if (options.memory_sampling == MemorySampling::rounded_continuous) {
        // M * (1.24 - 0.90 * u), rounded to nearest (ties upward).
        constexpr auto denominator = 100 * uniform_denominator;
        const auto numerator = options.memory_scale * (124 * uniform_denominator - 90ULL * draw);
        return static_cast<unsigned>((numerator + denominator / 2) / denominator);
    }
    return options.beta_alphabet[(std::uint64_t(draw) * options.beta_alphabet.size()) >> 32];
}

struct Graph {
    std::vector<std::uint64_t> check_offsets;
    std::vector<std::uint32_t> columns;
    std::vector<unsigned> variable_offsets, variable_edges;

    Graph(std::vector<std::uint64_t> indptr, std::vector<std::uint32_t> indices, std::size_t vars)
        : check_offsets(std::move(indptr)), columns(std::move(indices)) {
        constexpr auto bound = std::numeric_limits<int>::max() / 256;
        if (check_offsets.empty() || check_offsets.size() > bound || vars > bound ||
            columns.size() > bound || check_offsets.front() != 0 ||
            check_offsets.back() != columns.size() ||
            !std::is_sorted(check_offsets.begin(), check_offsets.end())) {
            throw std::invalid_argument("Invalid or too large binary CSR detector matrix.");
        }

        variable_offsets.resize(vars + 1);
        for (std::size_t row = 0; row < checks(); ++row) {
            const auto begin = check_offsets[row], end = check_offsets[row + 1];
            for (auto edge = begin; edge != end; ++edge) {
                const auto col = columns[edge];
                if (col >= vars || (edge != begin && columns[edge - 1] >= col)) {
                    throw std::invalid_argument("CSR rows must contain sorted unique valid columns.");
                }
                ++variable_offsets[col + 1];
            }
        }
        std::partial_sum(variable_offsets.begin(), variable_offsets.end(), variable_offsets.begin());
        variable_edges.resize(columns.size());
        auto cursors = variable_offsets;
        for (unsigned edge = 0; edge < columns.size(); ++edge) {
            variable_edges[cursors[columns[edge]]++] = edge;
        }
    }

    std::size_t checks() const noexcept { return check_offsets.size() - 1; }

    unsigned count_unsatisfied(const Bit* target, const Bit* correction,
                               bool stop_at_first, std::vector<unsigned>* support = nullptr) const {
        unsigned count = 0;
        for (unsigned row = 0; row < checks(); ++row) {
            auto parity = target[row];
            for (auto e = check_offsets[row]; e < check_offsets[row + 1]; ++e) {
                parity ^= correction[columns[e]];
            }
            if (parity != 0) {
                if (stop_at_first) {
                    return 1;
                }
                ++count;
                if (support != nullptr) {
                    support->push_back(row);
                }
            }
        }
        return count;
    }
};

template <class T>
struct State {
    std::vector<T> v2c, c2v, marginal;
    std::vector<T> cycle_v2c, cycle_marginal;
    std::vector<unsigned> beta;
    std::vector<const T*> memory_rows;
    std::vector<double> gamma;
    std::vector<int> product_prior;
    std::vector<std::uint8_t> hard;

    State(std::size_t edges, std::size_t vars)
        : v2c(edges), c2v(edges), marginal(vars), beta(vars), memory_rows(vars), gamma(vars),
          product_prior(vars), hard(vars) {}
};

Options validate(Options options) {
    const auto scale = options.memory_scale;
    const auto budget = std::uint64_t(options.initial_leg_iterations) +
                        std::uint64_t(options.subsequent_leg_iterations) * options.maximum_subsequent_legs;
    if (options.magnitude_bits < 1 || options.magnitude_bits > max_magnitude_bits ||
        !(options.llr_scale > 0.0 && std::isfinite(options.llr_scale)) ||
        !scale || scale > 16 || (scale & (scale - 1)) != 0 ||
        !options.initial_leg_iterations || !options.subsequent_leg_iterations ||
        budget >= std::numeric_limits<int>::max()) {
        throw std::invalid_argument("Invalid numerical format or iteration budget.");
    }
    if (options.memory_sampling == MemorySampling::discrete) {
        if (options.beta_alphabet.empty() || options.beta_alphabet.size() > 2 * scale + 1) {
            throw std::invalid_argument("Expected a nonempty discrete beta alphabet.");
        }
        auto beta = options.beta_alphabet;
        std::sort(beta.begin(), beta.end());
        if (beta.back() > 2 * scale || std::adjacent_find(beta.begin(), beta.end()) != beta.end()) {
            throw std::invalid_argument("Beta alphabet must contain unique coefficients in [0, 2*M].");
        }
    }
    if ((options.arithmetic == Arithmetic::integer && options.memory_sampling == MemorySampling::continuous) ||
        (options.arithmetic == Arithmetic::floating && options.memory_sampling == MemorySampling::rounded_continuous)) {
        throw std::invalid_argument("Incompatible arithmetic and memory sampling.");
    }
    return options;
}

std::vector<double> log_odds(const std::vector<double>& probabilities) {
    std::vector<double> llrs;
    llrs.reserve(probabilities.size());
    for (const double p : probabilities) {
        if (!(p >= 0 && p <= 0.5)) {
            throw std::invalid_argument("Fault probabilities must lie in [0, 0.5].");
        }
        // Smallest positive representable prior provides a finite floating control.
        llrs.push_back(p == 0 ? -std::log(std::numeric_limits<double>::denorm_min())
                             : std::log1p(-p) - std::log(p));
    }
    return llrs;
}

void require_bits(const Bit* syndrome, std::size_t size) {
    for (std::size_t row = 0; row < size; ++row) {
        if (syndrome[row] > 1) {
            throw std::invalid_argument("Syndrome contains a value other than 0 or 1.");
        }
    }
}

void check_ternary_row(const Message* incoming, Message* outgoing, std::size_t degree,
                       bool parity) noexcept {
    std::size_t zero_index = degree;
    for (std::size_t index = 0; index < degree; ++index) {
        const auto value = incoming[index];
        if (value == 0) {
            if (zero_index != degree) {
                // Every exclusive set contains a zero once two zeros are present.
                std::fill_n(outgoing, degree, Message(0));
                return;
            }
            zero_index = index;
        }
        parity ^= value < 0;
    }
    const Message sign = parity ? -1 : 1;
    if (zero_index != degree) {
        std::fill_n(outgoing, degree, Message(0));
        outgoing[zero_index] = sign;
    } else {
        for (std::size_t index = 0; index < degree; ++index) {
            outgoing[index] = sign * incoming[index];
        }
    }
}

template <class T>
void check_update(const Graph& graph, State<T>& state, const Bit* syndrome,
                  unsigned iteration, int qmax) noexcept {
    constexpr bool integer = std::is_same_v<T, Message>;
    using Value = std::conditional_t<integer, unsigned, double>;
    T force;
    if constexpr (integer) {
        force = static_cast<T>(qmax);
    } else {
        force = 1e6;
    }
    double alpha = 1.0;
    if constexpr (!integer) {
        alpha -= std::ldexp(1.0, -static_cast<int>(iteration));
    }
    for (std::size_t row = 0; row < graph.checks(); ++row) {
        const auto begin = graph.check_offsets[row], end = graph.check_offsets[row + 1];
        if (end - begin <= 1) {
            if (end != begin) {
                state.c2v[begin] = syndrome[row] ? -force : force;
            }
            continue;
        }

        if constexpr (integer) {
            if (qmax == 1) {
                // Shift-and-subtract leaves magnitudes 0 and 1 unchanged from t=1.
                check_ternary_row(state.v2c.data() + begin, state.c2v.data() + begin,
                                  end - begin, syndrome[row] != 0);
                continue;
            }
        }

        auto min1 = std::numeric_limits<Value>::max(), min2 = min1;
        auto min_edge = begin;
        bool parity = syndrome[row] != 0;
        for (auto edge = begin; edge != end; ++edge) {
            const T value = state.v2c[edge];
            parity ^= value < 0;
            const auto magnitude = static_cast<Value>(value < 0 ? -value : value);
            if (magnitude < min1) {
                min2 = min1;
                min1 = magnitude;
                min_edge = edge;
            } else if (magnitude < min2) {
                min2 = magnitude;
            }
        }
        if constexpr (integer) {
            min1 = normalize(min1, iteration);
            min2 = normalize(min2, iteration);
        } else {
            min1 *= alpha;
            min2 *= alpha;
        }
        for (auto edge = begin; edge != end; ++edge) {
            const auto magnitude = static_cast<T>(edge == min_edge ? min2 : min1);
            const bool negative = parity ^ (state.v2c[edge] < 0);
            state.c2v[edge] = magnitude != 0 && negative ? -magnitude : magnitude;
        }
    }
}

}  // namespace

struct Decoder::Impl {
    const Options options;
    const Graph graph;
    const std::vector<double> llr;
    const int qmax;
    const unsigned levels;
    std::vector<Bit> priors;
    std::vector<Message> initial_effective, subsequent_effective;
    std::vector<int> initial_products, subsequent_products;

    Impl(std::vector<std::uint64_t> indptr, std::vector<std::uint32_t> indices,
         std::vector<double> probabilities, Options config)
        : options(validate(std::move(config))),
          graph(std::move(indptr), std::move(indices), probabilities.size()),
          llr(log_odds(probabilities)), qmax((1 << options.magnitude_bits) - 1),
          levels(2 * qmax + 1) {
        if (options.arithmetic == Arithmetic::integer) {
            priors.reserve(llr.size());
            for (std::size_t col = 0; col < llr.size(); ++col) {
                priors.push_back(static_cast<Bit>(probabilities[col] == 0 ? qmax :
                                 quantize_prior(llr[col], options.llr_scale, qmax)));
            }
            build_tables(8, initial_effective, initial_products);
            build_tables(options.memory_scale, subsequent_effective, subsequent_products);
        }
    }

    void build_tables(unsigned scale, std::vector<Message>& table, std::vector<int>& products) {
        const auto product = options.memory_product == MemoryProduct::reduced ? reduced_product : exact_product;
        products.resize((2 * scale + 1) * levels);
        table.resize((2 * scale + 1) * (qmax + 1) * levels);
        for (unsigned beta = 0; beta <= 2 * scale; ++beta) {
            auto* const terms = products.data() + beta * levels + qmax;
            for (int value = -qmax; value <= qmax; ++value) {
                terms[value] = product(value, beta, scale);
            }
            for (int prior = 0; prior <= qmax; ++prior) {
                auto* const effective = table.data() + (beta * (qmax + 1) + prior) * levels + qmax;
                for (int prev = -qmax; prev <= qmax; ++prev) {
                    effective[prev] = static_cast<Message>(saturate(terms[prior] + prev - terms[prev], qmax));
                }
            }
        }
    }

    template <class T>
    void begin_leg(State<T>& state, unsigned leg, std::uint64_t shot_key, Diagnostics* diagnostics) const {
        constexpr bool integer = std::is_same_v<T, Message>;
        const unsigned scale = leg == 0 ? 8 : options.memory_scale;
        const auto& effective = leg == 0 ? initial_effective : subsequent_effective;
        const auto& products = leg == 0 ? initial_products : subsequent_products;
        std::array<std::uint64_t, 33> beta_counts{};
        for (unsigned col = 0; col < llr.size(); ++col) {
            if constexpr (integer) {
                const unsigned beta = leg == 0 ? 7 :
                    mode(options, uniform(shot_key, leg, col));
                state.beta[col] = beta;
                state.memory_rows[col] = effective.data() + (beta * (qmax + 1) + priors[col]) * levels + qmax;
                state.product_prior[col] = products[beta * levels + qmax + priors[col]];
            } else {
                const auto draw = leg == 0 ? 0 : uniform(shot_key, leg, col);
                if (leg == 0) {
                    state.gamma[col] = 0.125;
                    state.beta[col] = 7;
                } else if (options.memory_sampling == MemorySampling::continuous) {
                    state.gamma[col] = -0.24 + (0.90 / uniform_denominator) * draw;
                } else {
                    state.beta[col] = mode(options, draw);
                    state.gamma[col] = 1.0 - static_cast<double>(state.beta[col]) / scale;
                }
            }
            if (diagnostics != nullptr && (integer || leg == 0 ||
                options.memory_sampling == MemorySampling::discrete)) {
                ++beta_counts[state.beta[col]];
            }
        }
        if (diagnostics != nullptr) {
            auto& by_leg = leg == 0 ? diagnostics->beta_counts_initial : diagnostics->beta_counts_subsequent;
            for (unsigned beta = 0; beta < beta_counts.size(); ++beta) {
                if (beta_counts[beta] != 0) {
                    auto key = std::to_string(scale) + ":" + std::to_string(beta);
                    diagnostics->beta_counts[key] += beta_counts[beta];
                    by_leg[key] += beta_counts[beta];
                }
            }
        }
        for (std::size_t edge = 0; edge < graph.columns.size(); ++edge) {
            const auto col = graph.columns[edge];
            if constexpr (integer) {
                state.v2c[edge] = priors[col];
            } else {
                state.v2c[edge] = llr[col];
            }
        }
    }

    void observe_memory(Diagnostics& d, TrajectoryRow& row, int q, int old, unsigned beta,
                        unsigned scale, const int* products, int prior_product) const noexcept {
        const int old_product = products[old];
        const int effective = prior_product + old - old_product;
        d.effective_prior_saturated += std::abs(effective) >= qmax;
        d.effective_prior_clipped += std::abs(effective) > qmax;
        const int errors[] = {std::abs(prior_product - exact_product(q, beta, scale)),
                              std::abs(old_product - exact_product(old, beta, scale))};
        d.memory_product_truncations += unsigned(errors[0] != 0) + unsigned(errors[1] != 0);
        d.memory_product_abs_error_sum += errors[0] + errors[1];
        const bool cancellation = beta != scale && old != q && effective == q;
        d.memory_cancellations += cancellation;
        row.zero_memory_contributions += cancellation;
    }

    template <class T, bool observe>
    void variable_update(State<T>& state, unsigned scale, TrajectoryRow& row,
                         Diagnostics* d) const {
        constexpr bool integer = std::is_same_v<T, Message>;
        using Wide = std::conditional_t<integer, int, double>;
        const auto& table = row.result.leg == 1 ? initial_products : subsequent_products;
        for (std::size_t col = 0; col < llr.size(); ++col) {
            const auto begin = graph.variable_offsets[col], end = graph.variable_offsets[col + 1];
            const T previous = state.marginal[col];
            Wide effective;
            if constexpr (integer) {
                effective = state.memory_rows[col][previous];
                if constexpr (observe) {
                    observe_memory(*d, row, priors[col], previous, state.beta[col], scale,
                                   table.data() + state.beta[col] * levels + qmax, state.product_prior[col]);
                }
            } else {
                const auto gamma = state.gamma[col];
                effective = llr[col] * (1.0 - gamma) + previous * gamma;
            }
            Wide total = effective;
            for (auto k = begin; k != end; ++k) {
                total += state.c2v[graph.variable_edges[k]];
            }
            if constexpr (!integer) {
                if (!std::isfinite(total)) {
                    throw std::overflow_error("Non-finite floating Relay marginal.");
                }
            }
            const Bit hard = total <= 0;
            if constexpr (observe) {
                row.hard_weight += hard;
                row.hard_changes += hard != state.hard[col];
                d->marginal_zero += total == 0;
                const double magnitude = std::abs(total), effective_magnitude = std::abs(effective);
                d->max_abs_accumulator = std::max(d->max_abs_accumulator, magnitude);
                d->effective_prior_abs_sum += effective_magnitude;
                d->max_abs_effective_prior = std::max(d->max_abs_effective_prior, effective_magnitude);
                if constexpr (integer) {
                    row.saturated_marginals += magnitude >= qmax;
                }
                if (!row.full_marginal.empty()) {
                    row.full_marginal[col] = total;
                    row.effective_prior[col] = effective;
                }
            }
            state.hard[col] = hard;
            if constexpr (integer) {
                state.marginal[col] = static_cast<T>(saturate(total, qmax));
            } else {
                state.marginal[col] = total;
            }
            for (auto k = begin; k != end; ++k) {
                const auto edge = graph.variable_edges[k];
                const Wide extrinsic = total - state.c2v[edge];
                if constexpr (integer) {
                    state.v2c[edge] = static_cast<T>(saturate(extrinsic, qmax));
                } else {
                    state.v2c[edge] = extrinsic;
                }
            }
        }
        if constexpr (observe) {
            d->variable_updates += llr.size();
            d->edge_updates += graph.columns.size();
            d->marginal_saturated += row.saturated_marginals;
            for (std::size_t e = 0; e < graph.columns.size(); ++e) {
                row.zero_messages += unsigned(state.c2v[e] == 0) + unsigned(state.v2c[e] == 0);
                if constexpr (integer) {
                    ++d->c2v_occupancy[qmax + state.c2v[e]];
                    ++d->v2c_occupancy[qmax + state.v2c[e]];
                    row.saturated_messages += unsigned(std::abs(state.c2v[e]) == qmax) +
                                              unsigned(std::abs(state.v2c[e]) == qmax);
                }
            }
        }
    }

    template <class T, bool observe>
    Result run(State<T>& state, const Bit* target, std::uint64_t shot, Bit* correction,
               unsigned cap = 0, Diagnostics* diagnostics = nullptr, bool include_states = false,
               bool force = false, bool include_trajectory = true,
               bool permit_cycle_skip = false) const {
        constexpr bool integer = std::is_same_v<T, Message>;
        require_bits(target, graph.checks());
        Result result;
        if (options.zero_syndrome_shortcut && !force &&
            (graph.checks() == 0 || std::none_of(target, target + graph.checks(), [](Bit v) { return v != 0; }))) {
            std::fill_n(correction, llr.size(), Bit(0));
            return result;
        }

        if constexpr (integer) {
            state.marginal.assign(priors.begin(), priors.end());
        } else {
            state.marginal = llr;
        }
        std::transform(state.marginal.begin(), state.marginal.end(), state.hard.begin(),
                       [](T x) { return x <= 0; });
        const auto shot_key = mix(options.seed) ^ mix(shot + UINT64_C(0x9e3779b97f4a7c15));
        const unsigned budget = options.initial_leg_iterations +
                                options.maximum_subsequent_legs * options.subsequent_leg_iterations;
        const unsigned limit = cap == 0 ? budget : std::min(budget, cap);
        for (unsigned leg = 0; leg <= options.maximum_subsequent_legs && unsigned(result.iterations) < limit; ++leg) {
            begin_leg(state, leg, shot_key, diagnostics);
            result.leg = static_cast<int>(leg + 1);
            const unsigned scale = leg == 0 ? 8 : options.memory_scale;
            const unsigned leg_budget = leg == 0 ? options.initial_leg_iterations : options.subsequent_leg_iterations;
            const unsigned steps = std::min(leg_budget, limit - unsigned(result.iterations));
            unsigned checkpoint = 0;
            for (unsigned local = 1; local <= steps; ++local) {
                ++result.iterations;
                ++result.executed;
                TrajectoryRow row;
                row.local_iteration = local;
                row.result = result;
                if constexpr (observe) {
                    if (include_states) {
                        row.full_marginal.resize(llr.size());
                        row.effective_prior.resize(llr.size());
                    }
                }
                check_update(graph, state, target, local, qmax);
                variable_update<T, observe>(state, scale, row, diagnostics);
                result.unsatisfied = graph.count_unsatisfied(
                    target, state.hard.data(), !observe,
                    include_states ? &row.unsatisfied_check_support : nullptr);
                if constexpr (observe) {
                    row.result = result;
                    if (include_states) {
                        row.c2v.assign(state.c2v.begin(), state.c2v.end());
                        row.v2c.assign(state.v2c.begin(), state.v2c.end());
                        row.marginal.assign(state.marginal.begin(), state.marginal.end());
                        row.correction = state.hard;
                        if constexpr (integer) {
                            row.beta = state.beta;
                        } else {
                            row.gamma = state.gamma;
                        }
                    }
                    if (include_trajectory) {
                        diagnostics->trajectory.push_back(std::move(row));
                    }
                }
                if (result.unsatisfied == 0 && !force) {
                    std::copy(state.hard.begin(), state.hard.end(), correction);
                    return result;
                }
                if constexpr (integer && !observe) {
                    if (permit_cycle_skip && local + 1 < steps) {
                        // From N onward, x >> t is zero for every legal message.
                        // Compare a complete post-iteration state within one fixed-beta leg.
                        // Both candidate periods have already had all their states checked.
                        const unsigned period = local - checkpoint;
                        if (checkpoint != 0 && period <= 2 && state.v2c == state.cycle_v2c &&
                            state.marginal == state.cycle_marginal) {
                            const unsigned skipped = (steps - local) / period * period;
                            result.iterations += static_cast<int>(skipped);
                            local += skipped;
                            checkpoint = 0;
                        } else if (local >= options.magnitude_bits && local >= 4 &&
                                   (local & (local - 1)) == 0) {
                            state.cycle_v2c = state.v2c;
                            state.cycle_marginal = state.marginal;
                            checkpoint = local;
                        }
                    }
                }
            }
        }
        if constexpr (!observe) {
            result.unsatisfied = graph.count_unsatisfied(target, state.hard.data(), false);
        }
        std::copy(state.hard.begin(), state.hard.end(), correction);
        return result;
    }

    template <class T>
    void batch(const Bit* syndromes, const std::uint64_t* shots, std::size_t count,
               Bit* corrections, int* iterations, int* legs, int* unsatisfied,
               std::uint64_t* nanoseconds, int* executed, bool skip_cycles) const {
        State<T> state(graph.columns.size(), llr.size());
        const auto rows = graph.checks();
        for (std::size_t shot = 0; shot < count; ++shot) {
            const auto start = nanoseconds != nullptr ? std::chrono::steady_clock::now()
                                                     : std::chrono::steady_clock::time_point{};
            const auto result = run<T, false>(state, rows == 0 ? syndromes : syndromes + shot * rows,
                                              shots[shot], llr.empty() ? corrections :
                                                                        corrections + shot * llr.size(), 0, nullptr, false, false, true,
                                              skip_cycles);
            if (nanoseconds != nullptr) {
                nanoseconds[shot] = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - start).count();
            }
            if (executed != nullptr) {
                executed[shot] = result.executed;
            }
            iterations[shot] = result.iterations;
            legs[shot] = result.leg;
            unsatisfied[shot] = result.unsatisfied;
        }
    }
};

Decoder::Decoder(std::vector<std::uint64_t> indptr, std::vector<std::uint32_t> indices,
                 std::vector<double> priors, Options options)
    : impl_(std::make_unique<Impl>(std::move(indptr), std::move(indices),
                                   std::move(priors), std::move(options))) {}

Decoder::~Decoder() = default;
Decoder::Decoder(Decoder&&) noexcept = default;
Decoder& Decoder::operator=(Decoder&&) noexcept = default;

std::size_t Decoder::checks() const noexcept { return impl_->graph.checks(); }
std::size_t Decoder::variables() const noexcept { return impl_->llr.size(); }

void Decoder::decode_batch(const std::uint8_t* syndromes, const std::uint64_t* shots, std::size_t count,
                           std::uint8_t* corrections, int* iterations, int* legs,
                           int* unsatisfied, std::uint64_t* nanoseconds, int* executed, bool skip_cycles) const {
    if (impl_->options.arithmetic == Arithmetic::integer) {
        impl_->batch<Message>(syndromes, shots, count, corrections, iterations, legs, unsatisfied,
                              nanoseconds, executed, skip_cycles);
    } else {
        impl_->batch<double>(syndromes, shots, count, corrections, iterations, legs, unsatisfied,
                              nanoseconds, executed, skip_cycles);
    }
}

Diagnostics Decoder::diagnose(const std::uint8_t* syndrome, std::uint64_t shot, unsigned cap,
                              bool include_states, bool force, bool include_trajectory) const {
    if (include_states && !include_trajectory) {
        throw std::invalid_argument("State output requires a trajectory.");
    }
    const auto& config = impl_->options;
    const auto budget = config.initial_leg_iterations +
                        config.maximum_subsequent_legs * config.subsequent_leg_iterations;
    const auto steps = cap == 0 ? budget : std::min(budget, cap);
    const auto state_values = 2 * impl_->graph.columns.size() + 4 * variables();
    if (include_states && std::uint64_t(state_values) * steps > (UINT64_C(64) << 20) / sizeof(double)) {
        throw std::invalid_argument("Requested state trajectory exceeds 64 MiB. Set a smaller iteration cap.");
    }
    Diagnostics diagnostics;
    diagnostics.correction.resize(variables());
    if (impl_->options.arithmetic == Arithmetic::integer) {
        diagnostics.qmax = impl_->qmax;
        diagnostics.c2v_occupancy.resize(impl_->levels);
        diagnostics.v2c_occupancy.resize(impl_->levels);
        State<Message> state(impl_->graph.columns.size(), variables());
        diagnostics.result = impl_->run<Message, true>(
            state, syndrome, shot, diagnostics.correction.data(), cap, &diagnostics, include_states, force, include_trajectory);
    } else {
        State<double> state(impl_->graph.columns.size(), variables());
        diagnostics.result = impl_->run<double, true>(
            state, syndrome, shot, diagnostics.correction.data(), cap, &diagnostics, include_states, force, include_trajectory);
    }
    impl_->graph.count_unsatisfied(syndrome, diagnostics.correction.data(), false,
                                   &diagnostics.unsatisfied_check_support);
    for (unsigned column = 0; column < diagnostics.correction.size(); ++column) {
        if (diagnostics.correction[column] != 0) {
            diagnostics.variable_support.push_back(column);
        }
    }
    return diagnostics;
}

}  // namespace integer_relay_bp
