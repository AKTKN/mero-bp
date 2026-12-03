#include "test_support.hpp"

#include "mero/decoder.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Bits = std::vector<std::uint8_t>;
using mero_test::exact;
using mero_test::throws;
using mero_test::within_ulps;

struct Matrix {
    std::size_t variables;
    std::vector<std::uint64_t> offsets;
    std::vector<std::uint32_t> columns;

    mero::CsrMatrixView view() const {
        return {offsets.size() - 1, variables, offsets.data(), columns.data(), columns.size()};
    }
};

void test_nontrivial_small_graphs() {
    const Matrix two{2, {0, 2}, {0, 1}};
    const Matrix last{2, {0, 1}, {1}};
    double probabilities[]{0.1, 0.2};
    mero::Decoder pair(two.view(), last.view(), probabilities, mero::PriorFormat::probability);
    probabilities[1] = 0.48;
    const std::uint8_t one[]{1};
    const std::uint8_t zero[]{0};
    std::uint8_t observable = 0;
    double marginal[3]{};
    const auto odd = pair.decode(one, 0, &observable, marginal);
    REQUIRE(odd.converged && odd.iterations == 1);
    REQUIRE(pair.hard_candidate() == Bits{0, 1});
    REQUIRE(observable == 1);
    REQUIRE(odd.correction_weight == std::log(4.0));
    REQUIRE(within_ulps(marginal[0], std::log(9.0 / 4.0)));
    REQUIRE(within_ulps(marginal[1], -std::log(9.0 / 4.0)));
    const auto even = pair.decode(zero, 0, &observable, marginal);
    REQUIRE(even.converged && even.iterations == 0);
    REQUIRE(pair.hard_candidate() == Bits{0, 0});
    REQUIRE(observable == 0);
    REQUIRE(exact(even.correction_weight, +0.0));
    REQUIRE(marginal[0] == std::log(9.0));
    REQUIRE(marginal[1] == std::log(4.0));

    const Matrix chain{3, {0, 2, 4}, {0, 1, 1, 2}};
    const Matrix first{3, {0, 1}, {0}};
    const double chain_prior[]{0.1, 0.2, 0.3};
    const std::uint8_t chain_syndrome[]{1, 0};
    mero::Decoder chain_decoder(chain.view(), first.view(), chain_prior, mero::PriorFormat::probability);
    const auto chain_result = chain_decoder.decode(chain_syndrome, 0, &observable, marginal);
    REQUIRE(chain_result.converged && chain_result.iterations == 2);
    REQUIRE(chain_decoder.hard_candidate() == Bits{1, 0, 0});
    REQUIRE(observable == 1);
    REQUIRE(chain_result.correction_weight == std::log(9.0));
    REQUIRE(marginal[0] < 0 && marginal[1] > 0 && marginal[2] > 0);

    const double tied[]{1.0, 1.0};
    mero::Parameters cap;
    cap.max_iterations = 1;
    mero::Decoder tie(two.view(), last.view(), tied, mero::PriorFormat::llr, cap);
    const auto tie_result = tie.decode(one, 0, &observable, marginal);
    REQUIRE(!tie_result.converged && tie_result.iterations == 1);
    REQUIRE(tie.hard_candidate() == Bits{1, 1});
    REQUIRE(observable == 1);
    REQUIRE(exact(marginal[0], +0.0) && exact(marginal[1], +0.0));

    const Matrix contradictory{1, {0, 1, 2, 2}, {0, 0}};
    const Matrix no_observables{1, {0}, {}};
    const std::uint8_t unsatisfiable[]{1, 0, 1};
    cap.max_iterations = 76;
    mero::Decoder bad(contradictory.view(), no_observables.view(), tied, mero::PriorFormat::llr, cap);
    const auto bad_result = bad.decode(unsatisfiable, 12);
    REQUIRE(!bad_result.converged && bad_result.iterations == cap.max_iterations);

    const double over_clip[]{145, 170};
    cap.max_iterations = 0;
    mero::Decoder none(two.view(), last.view(), over_clip, mero::PriorFormat::llr, cap);
    const auto none_result = none.decode(one, 0, &observable, marginal);
    REQUIRE(!none_result.converged && none_result.iterations == 0);
    REQUIRE(none.hard_candidate() == Bits{0, 0});
    REQUIRE(exact(none_result.correction_weight, +0.0));
    REQUIRE(observable == 0);
    REQUIRE(marginal[0] == 145 && marginal[1] == 170);
}

struct PulseProbe {
    mero::Decoder* decoder;
    std::vector<std::uint32_t> selected;
};

void watch_first_pulse(std::uint32_t iteration, const double* marginal, const double* v2c,
                       const double* c2v, const double* edge_history, const std::uint8_t* hard,
                       void* context) {
    auto& trace = *static_cast<PulseProbe*>(context);
    const bool odd_parity = (hard[0] + hard[1]) % 2 == 1;
    REQUIRE(odd_parity == (iteration == 61));
    if (iteration == 1) {
        const std::uint8_t syndrome[]{1};
        REQUIRE(throws<std::runtime_error>([&] { trace.decoder->decode(syndrome, 0); }));
    }
    if (iteration == 1 || iteration == 2 || iteration == 3 || iteration == 60 || iteration == 61) {
        trace.selected.push_back(iteration);
    }
    if (iteration < 3) {
        REQUIRE(exact(marginal[0], +0.0) && exact(marginal[1], +0.0));
        REQUIRE(v2c[0] == 1 && v2c[1] == 1);
        REQUIRE(c2v[0] == -1 && c2v[1] == -1);
        REQUIRE(edge_history[0] == -1 && edge_history[1] == -1);
    } else if (iteration == 3) {
        // Two completed zero marginals and six initialized ones give gamma=4/35.
        REQUIRE(exact(marginal[0], +0.0) && exact(marginal[1], +0.0));
        REQUIRE(v2c[0] == 0x1.e2be2be2be2bep-1 && v2c[1] == v2c[0]);
        REQUIRE(c2v[0] == -1 && c2v[1] == -1);
        REQUIRE(edge_history[0] == -0x1.1d41d41d41d42p+0 && edge_history[1] == edge_history[0]);
    } else if (iteration == 60) {
        REQUIRE(marginal[0] == 0x1.136d979e43798p-4 && marginal[1] == marginal[0]);
        REQUIRE(v2c[0] == 0x1.dd924d0c37864p-1 && v2c[1] == v2c[0]);
    } else if (iteration == 61) {
        // Single-edge recurrence from the specification, evaluated separately
        // in binary64. With shot 0, node 0 has zero positive push and node 1
        // subtracts 0.392 times its maximum positive V2C over passes 55–60.
        REQUIRE(marginal[0] == 0x1.136d979e43ce0p-4);
        REQUIRE(marginal[1] == -0x1.318f1c22030f8p-2);
        REQUIRE(c2v[0] == -0x1.dd924d0c37864p-1 && c2v[1] == c2v[0]);
        REQUIRE(hard[0] == 0 && hard[1] == 1);
    }
}

void test_offset_stop_and_reset() {
    const Matrix two{2, {0, 2}, {0, 1}};
    const Matrix last{2, {0, 1}, {1}};
    const double prior[]{1, 1};
    const std::uint8_t syndrome[]{1};
    mero::Parameters p;
    p.max_iterations = 62;
    mero::Decoder decoder(two.view(), last.view(), prior, mero::PriorFormat::llr, p);
    const auto memory = decoder.working_memory_bytes();
    const auto breakdown = decoder.memory_breakdown();
    REQUIRE(memory == std::accumulate(breakdown.begin(), breakdown.end(), std::size_t{0},
                                      [](auto sum, const auto& field) { return sum + field.second; }));
    PulseProbe probe{&decoder, {}};
    std::uint8_t observable = 0;
    double marginal[2]{};
    const auto result = decoder.decode(syndrome, 0, &observable, marginal, watch_first_pulse, &probe);
    REQUIRE(result.converged && result.iterations == 61);
    REQUIRE(result.correction_weight == 1);
    REQUIRE(observable == 1);
    REQUIRE(probe.selected == std::vector<std::uint32_t>{1, 2, 3, 60, 61});

    p.max_iterations = 60;
    mero::Decoder before_pulse(two.view(), last.view(), prior, mero::PriorFormat::llr, p, memory);
    REQUIRE(before_pulse.working_memory_bytes() == memory);
    const auto before = before_pulse.decode(syndrome, 0);
    REQUIRE(!before.converged && before.iterations == 60);
    p.max_iterations = std::numeric_limits<std::uint32_t>::max();
    mero::Decoder large_cap(two.view(), last.view(), prior, mero::PriorFormat::llr, p, memory);
    REQUIRE(large_cap.working_memory_bytes() == memory);
    REQUIRE(throws<std::exception>([&] {
        mero::Decoder too_small(two.view(), last.view(), prior, mero::PriorFormat::llr, p, memory - 1);
    }));

    for (int pass = 0; pass < 3; ++pass) {
        const std::uint8_t zero[]{0};
        const auto initial = decoder.decode(zero, 0, &observable, marginal);
        REQUIRE(initial.converged && initial.iterations == 0);
        REQUIRE(observable == 0 && marginal[0] == 1 && marginal[1] == 1);
        const auto repeated = decoder.decode(syndrome, 0, &observable, marginal);
        REQUIRE(repeated.converged && repeated.iterations == 61);
        REQUIRE(observable == 1 && marginal[1] == -0x1.318f1c22030f8p-2);
        REQUIRE(decoder.working_memory_bytes() == memory);
    }
    p.max_iterations = 62;
    p.offset.enabled = false;
    mero::Decoder disabled(two.view(), last.view(), prior, mero::PriorFormat::llr, p);
    REQUIRE(disabled.working_memory_bytes() < memory);
    const auto off = disabled.decode(syndrome, 0);
    REQUIRE(!off.converged && off.iterations == 62);
}

void test_native_batches() {
    // Only check 8 is nonempty, so the input must take the bit from its second byte.
    const Matrix checks{2, {0, 0, 0, 0, 0, 0, 0, 0, 0, 2}, {0, 1}};
    Matrix observables{2, {0}, {}};
    for (unsigned row = 0; row < 70; ++row) {
        observables.offsets.push_back(row + 1);
        observables.columns.push_back(row % 2);
    }
    const double prior[]{1, 1};
    mero::Parameters parameters;
    parameters.max_iterations = 61;
    mero::Decoder decoder(checks.view(), observables.view(), prior, mero::PriorFormat::llr, parameters);
    const std::uint64_t ids[]{0, 4, std::numeric_limits<std::uint64_t>::max()};
    const std::uint8_t inputs_packed[]{0, 1, 0, 1, 0, 0};
    std::array<std::uint8_t, 27> syndromes{};
    syndromes[8] = syndromes[17] = 1;
    std::array<std::uint8_t, 27> packed{};
    std::array<double, 3> weights{};
    std::array<std::uint32_t, 3> iterations{};
    std::array<std::uint8_t, 3> convergence{};
    std::array<double, 6> marginals{};
    decoder.decode_batch(3, inputs_packed, ids, true, true, packed.data(), weights.data(),
                         iterations.data(), convergence.data(), marginals.data());
    REQUIRE(iterations == std::array<std::uint32_t, 3>{61, 61, 0});
    REQUIRE(convergence == std::array<std::uint8_t, 3>{1, 1, 1});
    REQUIRE(weights == std::array<double, 3>{1, 1, 0});
    const std::array<std::uint8_t, 27> expected{
        170, 170, 170, 170, 170, 170, 170, 170, 42,
        85, 85, 85, 85, 85, 85, 85, 85, 21,
        0, 0, 0, 0, 0, 0, 0, 0, 0};
    REQUIRE(packed == expected);

    std::array<std::uint8_t, 210> unpacked{};
    decoder.decode_batch(2, syndromes.data() + 9, ids + 1, false, false, unpacked.data() + 70,
                         weights.data() + 1, iterations.data() + 1, convergence.data() + 1);
    decoder.decode_batch(1, syndromes.data(), ids, false, false, unpacked.data(), weights.data(),
                         iterations.data(), convergence.data());
    for (std::size_t shot = 0; shot < 3; ++shot) {
        std::array<std::uint8_t, 70> one{};
        double detail[2]{};
        const auto result = decoder.decode(syndromes.data() + 9 * shot, ids[shot], one.data(), detail);
        REQUIRE(result.correction_weight == weights[shot]);
        REQUIRE(result.iterations == iterations[shot]);
        REQUIRE(result.converged == convergence[shot]);
        REQUIRE(exact(detail[0], marginals[2 * shot]));
        REQUIRE(exact(detail[1], marginals[2 * shot + 1]));
        for (std::size_t bit = 0; bit < one.size(); ++bit) {
            REQUIRE(one[bit] == unpacked[70 * shot + bit]);
            REQUIRE(one[bit] == ((packed[9 * shot + bit / 8] >> (bit % 8)) & 1));
        }
    }
    decoder.decode_batch(0, nullptr, nullptr, false, false, nullptr, nullptr, nullptr, nullptr);
    const std::uint8_t bad_packed[]{0, 2};
    REQUIRE(throws<std::invalid_argument>([&] {
        decoder.decode_batch(1, bad_packed, ids, true, true, packed.data(), weights.data(),
                             iterations.data(), convergence.data());
    }));
    REQUIRE(decoder.decode(syndromes.data(), 0).converged);

    const Matrix empty{0, {0}, {}};
    mero::Decoder degenerate(empty.view(), empty.view(), nullptr, mero::PriorFormat::llr);
    degenerate.decode_batch(1, nullptr, ids, true, true, nullptr, weights.data(),
                            iterations.data(), convergence.data());
    REQUIRE(iterations[0] == 0 && convergence[0] == 1 && exact(weights[0], +0.0));
}

template <typename T>
T read_number(std::istream& stream) {
    T value{};
    REQUIRE(static_cast<bool>(stream >> value));
    return value;
}

template <typename T>
std::vector<T> read_numbers(std::istream& stream, std::size_t count) {
    std::vector<T> values(count);
    for (auto& value : values) {
        value = read_number<T>(stream);
    }
    return values;
}

Bits read_bits(std::istream& stream, std::size_t count) {
    Bits bits(count);
    for (auto& bit : bits) {
        const auto value = read_number<unsigned>(stream);
        REQUIRE(value == 0 || value == 1);
        bit = static_cast<std::uint8_t>(value);
    }
    return bits;
}

struct FixtureShot {
    std::uint64_t id;
    std::uint32_t iterations;
    bool convergence;
    std::size_t residual;
    Bits syndrome;
    Bits candidate;
    Bits prediction;
    std::vector<double> marginal;
};

Bits independent_product(const Matrix& matrix, const Bits& bits) {
    Bits result(matrix.offsets.size() - 1);
    for (std::size_t row = 0; row < result.size(); ++row) {
        unsigned active = 0;
        for (auto position = matrix.offsets[row]; position < matrix.offsets[row + 1]; ++position) {
            active += bits[matrix.columns[position]];
        }
        result[row] = active % 2;
    }
    return result;
}

void require_marginals(const double* actual, const std::vector<double>& expected) {
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (!exact(actual[i], expected[i])) {
            std::ostringstream error;
            error << "marginal " << i << " differs: expected " << std::hexfloat << expected[i]
                  << ", actual " << actual[i];
            throw std::runtime_error(error.str());
        }
    }
}

double fixture_weight(const std::vector<double>& prior, const FixtureShot& shot) {
    double weight = 0;
    for (std::size_t i = 0; i < prior.size(); ++i) {
        if (shot.candidate[i]) {
            weight += prior[i];
        }
    }
    return weight;
}

void verify_fixture_shot(mero::Decoder& decoder, const Matrix& checks, const Matrix& observables,
                         const std::vector<double>& prior, const FixtureShot& shot) {
    std::vector<double> marginal(prior.size());
    Bits predicted(shot.prediction.size());
    const auto result = decoder.decode(shot.syndrome.data(), shot.id, predicted.data(), marginal.data());
    REQUIRE(result.iterations == shot.iterations);
    REQUIRE(result.converged == shot.convergence);
    REQUIRE(decoder.hard_candidate() == shot.candidate);
    REQUIRE(predicted == shot.prediction);
    REQUIRE(predicted == independent_product(observables, decoder.hard_candidate()));
    const auto parity = independent_product(checks, decoder.hard_candidate());
    std::size_t residual = 0;
    for (std::size_t check = 0; check < parity.size(); ++check) {
        residual += parity[check] != shot.syndrome[check];
    }
    REQUIRE(residual == shot.residual);
    REQUIRE((residual == 0) == result.converged);
    REQUIRE(exact(result.correction_weight, fixture_weight(prior, shot)));
    require_marginals(marginal.data(), shot.marginal);
}

void verify_fixture_batch(mero::Decoder& decoder, const std::vector<double>& prior,
                          const std::vector<FixtureShot>& shots) {
    // Use a reordered short batch around the long runs to exercise explicit
    // identity and chunk boundaries with the same archived graph/workspace.
    const std::array<std::size_t, 4> order{3, 0, 1, 0};
    const auto checks = shots.front().syndrome.size();
    const auto observables = shots.front().prediction.size();
    Bits syndromes;
    std::vector<std::uint64_t> keys;
    for (const auto index : order) {
        const auto& shot = shots[index];
        keys.push_back(shot.id);
        syndromes.insert(syndromes.end(), shot.syndrome.begin(), shot.syndrome.end());
    }
    Bits predictions(order.size() * observables);
    std::vector<double> marginals(order.size() * prior.size());
    std::array<double, order.size()> weights{};
    std::array<std::uint32_t, order.size()> iterations{};
    std::array<std::uint8_t, order.size()> convergence{};
    decoder.decode_batch(1, syndromes.data(), keys.data(), false, false, predictions.data(),
                         weights.data(), iterations.data(), convergence.data(), marginals.data());
    decoder.decode_batch(order.size() - 1, syndromes.data() + checks, keys.data() + 1, false, false,
                         predictions.data() + observables, weights.data() + 1, iterations.data() + 1,
                         convergence.data() + 1, marginals.data() + prior.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        const auto& shot = shots[order[i]];
        REQUIRE(iterations[i] == shot.iterations);
        REQUIRE(convergence[i] == shot.convergence);
        REQUIRE(exact(weights[i], fixture_weight(prior, shot)));
        REQUIRE(std::equal(shot.prediction.begin(), shot.prediction.end(),
                           predictions.data() + i * observables));
        require_marginals(marginals.data() + i * prior.size(), shot.marginal);
    }
}

void verify_case(std::istream& fixture) {
    const auto name = read_number<std::string>(fixture);
    const auto m = read_number<std::size_t>(fixture);
    const auto n = read_number<std::size_t>(fixture);
    const auto k = read_number<std::size_t>(fixture);
    mero::Parameters parameters;
    parameters.max_iterations = read_number<std::uint32_t>(fixture);
    parameters.rng_seed = read_number<std::uint64_t>(fixture);
    const auto shots = read_number<std::size_t>(fixture);
    const auto edges = read_number<std::size_t>(fixture);
    const auto observable_nonzeros = read_number<std::size_t>(fixture);
    const Matrix checks{n, read_numbers<std::uint64_t>(fixture, m + 1),
                        read_numbers<std::uint32_t>(fixture, edges)};
    const Matrix observables{n, read_numbers<std::uint64_t>(fixture, k + 1),
                             read_numbers<std::uint32_t>(fixture, observable_nonzeros)};
    const auto prior = read_numbers<double>(fixture, n);
    mero::Decoder decoder(checks.view(), observables.view(), prior.data(), mero::PriorFormat::llr,
                          parameters);
    const auto bytes = decoder.working_memory_bytes();
    std::vector<FixtureShot> expected;
    for (std::size_t shot = 0; shot < shots; ++shot) {
        expected.push_back({read_number<std::uint64_t>(fixture), read_number<std::uint32_t>(fixture),
                            static_cast<bool>(read_number<unsigned>(fixture)),
                            read_number<std::size_t>(fixture), read_bits(fixture, m), read_bits(fixture, n),
                            read_bits(fixture, k), read_numbers<double>(fixture, n)});
    }
    for (const auto& shot : expected) {
        const auto start = std::chrono::steady_clock::now();
        try {
            verify_fixture_shot(decoder, checks, observables, prior, shot);
        } catch (const std::exception& exception) {
            throw std::runtime_error(name + " shot " + std::to_string(shot.id) + ": " + exception.what());
        }
        const std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start;
        std::cout << name << " shot=" << shot.id << " iterations=" << shot.iterations
                  << " converged=" << shot.convergence << " residual=" << shot.residual
                  << " owned_bytes=" << bytes << " elapsed_seconds=" << seconds.count() << '\n';
    }
    if (name == "bb144" && expected.size() == 5) {
        // The archived cap case is last. Verify reset on an immediate early
        // and zero-syndrome shot before exercising the next chunk.
        verify_fixture_shot(decoder, checks, observables, prior, expected.front());
        const FixtureShot zero{0, 0, true, 0, Bits(m), Bits(n), Bits(k), prior};
        verify_fixture_shot(decoder, checks, observables, prior, zero);
        verify_fixture_batch(decoder, prior, expected);
    }
    REQUIRE(decoder.working_memory_bytes() == bytes);
}

void verify_archive(const char* path) {
    std::ifstream fixture(path);
    const auto count = read_number<std::size_t>(fixture);
    for (std::size_t index = 0; index < count; ++index) {
        verify_case(fixture);
    }
    fixture >> std::ws;
    REQUIRE(fixture.eof());
}

} // namespace

int main(int argc, char** argv) {
    return mero_test::run([&] {
        if (argc == 2) {
            verify_archive(argv[1]);
            return;
        }
        REQUIRE(argc == 1);
        test_nontrivial_small_graphs();
        test_offset_stop_and_reset();
        test_native_batches();
    });
}
