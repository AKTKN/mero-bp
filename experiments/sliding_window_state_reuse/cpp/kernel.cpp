// PriorTilt update conventions audited against PriorTiltDecoder (IonQ, 2026,
// CC BY-NC-SA 4.0); Relay update conventions audited against relay-bp
// ((C) Copyright IBM 2025, Apache 2.0). Independent C++ implementation with
// resumable streaming state and a different RNG. See docs/ALGORITHMS.md.
#include "kernel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace sliding {
namespace {

static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
              "the audited sliding kernels require IEEE binary64");

constexpr std::uint64_t tilt_initial = 60;
constexpr std::uint64_t tilt_round = 6;
constexpr std::uint64_t relay_initial = 80;
constexpr std::uint64_t relay_leg = 60;
constexpr double relay_gamma0 = 0.125;
constexpr double relay_low = -0.24;
constexpr double relay_high = 0.66;
constexpr double largest = std::numeric_limits<double>::max();

struct TiltCoefficients {
    double probability;
    double positive;
    double negative;
    double threshold;
};

constexpr TiltCoefficients tilt_coefficients(std::uint64_t ordinal) {
    if (ordinal <= 120) {
        return {0.196, 0.5, 0.392, 1.4};
    }
    if (ordinal <= 1000) {
        return {0.118, 0.5, 0.56, 1.4};
    }
    return {0.1396, 0.2, 1.75, 2.1755};
}

std::uint64_t mix(std::uint64_t x) noexcept {
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

double gamma(const DrawKey& random, std::uint64_t ordinal, std::uint32_t global_var) {
    // Match the source's half-open uniform law. Capping the exceptionally
    // rounded upper endpoint still gives a representable value below high.
    const auto u = uniform_draw(random, DrawEvent::relay, ordinal, global_var);
    const auto value = relay_low + (relay_high - relay_low) * u;
    return std::min(value, std::nextafter(relay_high, relay_low));
}

void reset_messages(KernelState& s, const Graph& g) {
    s.v.resize(g.edge_var.size());
    s.c.assign(g.edge_var.size(), 0.0);
    for (std::size_t edge = 0; edge < g.edge_var.size(); ++edge) {
        s.v[edge] = g.prior[g.edge_var[edge]];
    }
}

void tilt_pulse(KernelState& s, const Graph& g, const DrawKey& random) {
    const auto ordinal = 1 + (s.clock - tilt_initial) / tilt_round;
    const auto phase = tilt_coefficients(ordinal);
    for (std::size_t i = 0; i < g.prior.size(); ++i) {
        auto& node = s.node[i];
        if (node.filled != tilt_round) {
            throw std::logic_error("PriorTilt pulse requires six completed history slots");
        }
        double total = 0.0;
        double lo = largest;
        double hi = -largest;
        for (const auto& slot : node.slots) {
            total += slot.posterior;
            lo = std::min(lo, slot.min_message);
            hi = std::max(hi, slot.max_message);
        }
        node.offset = 0.0;
        if (total < phase.threshold * g.prior[i]) {
            const auto u = uniform_draw(random, DrawEvent::prior_tilt, ordinal, g.global_vars[i]);
            node.offset = u < phase.probability ? phase.positive * std::fmax(-lo, 0.0)
                                               : -(phase.negative * std::fmax(hi, 0.0));
        }
        node.slots = {};
        node.filled = 0;
    }
    ++s.counters.prior_pulses;
}

void relay_reset(KernelState& s, const Graph& g, const DrawKey& random) {
    const auto ordinal = 1 + (s.clock - relay_initial) / relay_leg;
    for (std::size_t i = 0; i < g.prior.size(); ++i) {
        s.node[i].gamma = gamma(random, ordinal, g.global_vars[i]);
    }
    reset_messages(s, g);
    invalidate_cache(s);
    ++s.counters.relay_resets;
}

bool same_bits(double a, double b) noexcept {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

template <Family family>
bool message_negative(double value) noexcept {
    if constexpr (family == Family::relay) {
        return std::signbit(value);
    }
    return value <= 0.0;
}

template <Family family>
void check_update(const double* old_v, double* c, std::size_t degree, std::uint8_t syndrome) {
    double first = largest;
    double second = largest;
    bool negative = syndrome != 0;
    for (std::size_t e = 0; e < degree; ++e) {
        const double value = old_v[e];
        negative ^= message_negative<family>(value);
        const double magnitude = std::abs(value);
        const bool replaces_first = magnitude < first;
        const double accept_second = replaces_first ? first : magnitude;
        first = replaces_first ? magnitude : first;
        second = accept_second < second ? accept_second : second;
    }
    for (std::size_t e = 0; e < degree; ++e) {
        const double value = old_v[e];
        // When the minimum occurs twice, the second minimum is identical.
        const auto magnitude = std::abs(value) == first ? second : first;
        const bool sign = negative ^ message_negative<family>(value);
        c[e] = std::copysign(magnitude, sign ? -1.0 : 1.0);
    }
}

template <Family family>
double effective_prior(const KernelState& s, const Graph& g, std::size_t i) {
    const auto prior = g.prior[i];
    if constexpr (family == Family::relay) {
        if (prior == largest) {
            return prior;
        }
        const auto strength = s.node[i].gamma;
        return prior * (1.0 - strength) + s.marginal[i] * strength;
    }
    if constexpr (family == Family::prior_tilt) {
        return prior + s.node[i].offset;
    }
    return prior + 0.0;
}

template <bool collect>
void observe_extrema(double message, double& minimum, double& maximum) noexcept {
    if constexpr (collect) {
        minimum = std::min(minimum, message);
        maximum = std::max(maximum, message);
    }
}

// Compile the frequent short degrees as fixed-size, ordered recurrences.
// Prefixes and incoming values remain in registers until the suffix is known.
template <std::size_t degree, bool collect>
double update_short(const std::uint32_t* edges, const double* c, double* v, double field,
                    double& minimum, double& maximum) {
    std::uint32_t edge[degree];
    double incoming[degree], prefix[degree];
    for (std::size_t k = 0; k < degree; ++k) {
        edge[k] = edges[k];
        incoming[k] = c[edge[k]];
        prefix[k] = field;
        field += incoming[k];
    }
    double tail = 0.0;
    for (std::size_t k = degree; k != 0;) {
        --k;
        const auto message = prefix[k] + tail;
        v[edge[k]] = message;
        tail += incoming[k];
        observe_extrema<collect>(message, minimum, maximum);
    }
    return field;
}

template <Family family, bool active, bool collect = false>
void update_messages(KernelState& s, const Graph& g, const std::vector<std::uint8_t>& syndrome) {
    auto& signature = s.cache;
    std::uint64_t computed_c = 0;
    if constexpr (active) {
        if (!signature.valid) {
            signature.previous_v.resize(s.v.size());
            signature.previous_c.resize(s.c.size());
            signature.field.resize(g.prior.size());
            signature.target.resize(syndrome.size());
        }
    }

    for (std::size_t a = 0; a < syndrome.size(); ++a) {
        const auto first = g.row_ptr[a];
        const auto degree = g.row_ptr[a + 1] - first;
        if (!degree) {
            continue;
        }
        const auto* v = s.v.data() + first;
        if constexpr (active) {
            const auto bytes = degree * sizeof(double);
            auto* previous = signature.previous_v.data() + first;
            if (signature.valid && syndrome[a] == signature.target[a] &&
                std::memcmp(v, previous, bytes) == 0) {
                continue;
            }
            std::memcpy(previous, v, bytes);
            signature.target[a] = syndrome[a];
        }
        check_update<family>(v, s.c.data() + first, degree, syndrome[a]);
        if constexpr (active) {
            computed_c += degree;
        }
    }

    std::uint64_t computed_v = 0;
    std::uint64_t computed_r = 0;
    for (std::size_t i = 0; i < g.prior.size(); ++i) {
        const auto field = effective_prior<family>(s, g, i);
        const auto begin = g.var_ptr[i];
        const auto end = g.var_ptr[i + 1];
        bool unchanged = false;
        if constexpr (active) {
            if (signature.valid && same_bits(field, signature.field[i])) {
                unchanged = true;
                for (auto k = begin; k < end; ++k) {
                    const auto edge = g.var_edges[k];
                    if (!same_bits(s.c[edge], signature.previous_c[edge])) {
                        unchanged = false;
                        break;
                    }
                }
            }
        }
        double minimum = largest;
        double maximum = -largest;
        if (!unchanged) {
            double prefix = field;
            bool updated = false;
            if constexpr (!active) {
                const auto* edges = begin == end ? nullptr : g.var_edges.data() + begin;
                updated = true;
                switch (end - begin) {
                case 0:
                    break;
                case 1:
                    prefix = update_short<1, collect>(edges, s.c.data(), s.v.data(), field, minimum, maximum);
                    break;
                case 2:
                    prefix = update_short<2, collect>(edges, s.c.data(), s.v.data(), field, minimum, maximum);
                    break;
                case 3:
                    prefix = update_short<3, collect>(edges, s.c.data(), s.v.data(), field, minimum, maximum);
                    break;
                case 4:
                    prefix = update_short<4, collect>(edges, s.c.data(), s.v.data(), field, minimum, maximum);
                    break;
                default:
                    updated = false;
                    break;
                }
            }
            if (!updated) {
                for (auto k = begin; k < end; ++k) {
                    const auto edge = g.var_edges[k];
                    s.v[edge] = prefix;
                    prefix += s.c[edge];
                }
                double tail = 0.0;
                for (auto k = end; k != begin;) {
                    const auto edge = g.var_edges[--k];
                    const auto message = s.v[edge] + tail;
                    s.v[edge] = message;
                    tail += s.c[edge];
                    observe_extrema<collect>(message, minimum, maximum);
                    if constexpr (active) {
                        signature.previous_c[edge] = s.c[edge];
                    }
                }
            }
            s.marginal[i] = prefix;
            s.hard[i] = hard_bit(family, prefix);
            if constexpr (active) {
                computed_v += end - begin;
                ++computed_r;
                signature.field[i] = field;
            }
        }
        if constexpr (collect) {
            // A cache hit still records the extrema of the current real sweep.
            if (unchanged) {
                for (auto k = end; k != begin;) {
                    observe_extrema<true>(s.v[g.var_edges[--k]], minimum, maximum);
                }
            }
            auto& node = s.node[i];
            const auto posterior = s.marginal[i];
            observe_extrema<true>(posterior, minimum, maximum);
            node.slots[node.filled++] = {posterior, minimum, maximum, true};
        }
    }
    if constexpr (!active) {
        computed_c = s.c.size();
        computed_v = s.v.size();
        computed_r = g.prior.size();
    }
    signature.valid = active;
    s.counters.c2v += computed_c;
    s.counters.v2c += computed_v;
    s.counters.marginal_updates += computed_r;
    if constexpr (collect) {
        s.counters.real_history += g.prior.size();
    }
}

template <bool active>
void dispatch_messages(KernelState& s, const Graph& g, Family family,
                       const std::vector<std::uint8_t>& syndrome) {
    switch (family) {
    case Family::min_sum:
        update_messages<Family::min_sum, active>(s, g, syndrome);
        break;
    case Family::prior_tilt:
        if (s.clock >= tilt_initial - tilt_round) {
            update_messages<Family::prior_tilt, active, true>(s, g, syndrome);
        } else {
            update_messages<Family::prior_tilt, active>(s, g, syndrome);
        }
        break;
    case Family::relay:
        update_messages<Family::relay, active>(s, g, syndrome);
        break;
    }
}

bool meets_syndrome(const Graph& g, const std::vector<std::uint8_t>& s,
                    const std::vector<std::uint8_t>& hard) {
    for (std::size_t a = 0; a < s.size(); ++a) {
        auto residual = s[a];
        for (auto e = g.row_ptr[a]; e < g.row_ptr[a + 1]; ++e) {
            residual ^= hard[g.edge_var[e]];
        }
        if (residual != 0) {
            return false;
        }
    }
    return true;
}

}  // namespace

double uniform_draw(const DrawKey& key, DrawEvent event, std::uint64_t ordinal,
                    std::uint32_t global_var) {
    if (key.replay) {
        const auto value = key.replay(event, ordinal, global_var, key.replay_context);
        if (!(0.0 <= value && value < 1.0)) {
            throw std::invalid_argument("replayed draw is outside [0, 1)");
        }
        return value;
    }
    const auto family = event == DrawEvent::prior_tilt ? UINT64_C(0x5052494f5254494c)
                                                      : UINT64_C(0x52454c4159425021);
    auto hash = mix(key.seed ^ family);
    hash = mix(hash ^ key.shot_id);
    hash = key.persistent ? mix(hash ^ UINT64_C(0x5045525349535445))
                          : mix(mix(hash ^ UINT64_C(0x4c4f43414c434c4b)) ^ key.window_index);
    hash = mix(hash ^ ordinal);
    return static_cast<double>(mix(hash ^ global_var) >> 11) * 0x1p-53;
}

std::uint8_t prior_tilt_elapsed(std::uint64_t completed) noexcept {
    if (completed <= tilt_initial) {
        return static_cast<std::uint8_t>(completed > tilt_initial - tilt_round
                                        ? completed - (tilt_initial - tilt_round) : 0);
    }
    return static_cast<std::uint8_t>((completed - tilt_initial - 1) % tilt_round + 1);
}

bool hard_bit(Family, double marginal) noexcept {
    return marginal <= 0.0;
}

void invalidate_cache(KernelState& s) noexcept {
    s.cache.valid = false;
}

void initialize(KernelState& s, const Graph& g, Family family, std::uint64_t completed,
                const DrawKey& random) {
    s.clock = completed;
    reset_messages(s, g);
    s.node.assign(g.prior.size(), NodeState{});
    s.marginal = g.prior;
    s.hard.resize(g.prior.size());
    const auto filled = family == Family::prior_tilt ? prior_tilt_elapsed(completed) : 0;
    const auto leg = family == Family::relay && completed > relay_initial
                     ? 1 + (completed - relay_initial - 1) / relay_leg : 0;
    for (std::size_t i = 0; i < g.prior.size(); ++i) {
        auto& node = s.node[i];
        s.hard[i] = hard_bit(family, g.prior[i]);
        if (family == Family::relay) {
            node.gamma = leg == 0 ? relay_gamma0 : gamma(random, leg, g.global_vars[i]);
        }
        node.filled = filled;
        for (std::uint8_t slot = 0; slot < filled; ++slot) {
            const auto prior = g.prior[i];
            node.slots[slot] = {prior, prior, prior, false};
        }
    }
    invalidate_cache(s);
}

void sweep(KernelState& s, const Graph& g, Family family,
           const std::vector<std::uint8_t>& syndrome, const DrawKey& random, bool active) {
    if (syndrome.size() != g.global_checks.size()) {
        throw std::invalid_argument("local syndrome length differs from check count");
    }
    if (family == Family::prior_tilt && s.clock >= tilt_initial &&
        (s.clock - tilt_initial) % tilt_round == 0) {
        tilt_pulse(s, g, random);
    }
    if (family == Family::relay && s.clock >= relay_initial &&
        (s.clock - relay_initial) % relay_leg == 0) {
        relay_reset(s, g, random);
    }
    if (active) {
        dispatch_messages<true>(s, g, family, syndrome);
    } else {
        dispatch_messages<false>(s, g, family, syndrome);
    }
    ++s.clock;
    ++s.counters.sweeps;
}

NativeRelayResult decode_native_relay(const Graph& g, const std::vector<std::uint8_t>& syndrome,
                                      const DrawKey& random, std::uint64_t max_legs) {
    if (max_legs > (std::numeric_limits<std::uint64_t>::max() - relay_initial) / relay_leg) {
        throw std::invalid_argument("whole-shot relay budget overflows");
    }
    const auto limit = relay_initial + relay_leg * max_legs;
    KernelState state;
    initialize(state, g, Family::relay, 0, random);
    NativeRelayResult result;
    for (std::uint64_t t = 0; t < limit; ++t) {
        sweep(state, g, Family::relay, syndrome, random);
        if (meets_syndrome(g, syndrome, state.hard)) {
            return {state.hard, state.marginal, state.clock, true};
        }
        if (state.clock == relay_initial) {
            result.hard = state.hard;
            result.posterior = state.marginal;
        }
    }
    result.executed_sweeps = state.clock;
    return result;
}

}  // namespace sliding
