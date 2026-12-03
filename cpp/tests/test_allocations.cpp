#include "mero/decoder.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <vector>

namespace {

struct Allocation {
    void* original;
    std::size_t bytes;
};

std::atomic<std::size_t> live_bytes{0};
std::atomic<std::size_t> peak_bytes{0};
std::atomic<std::size_t> allocations{0};
std::atomic<std::size_t> deallocations{0};

struct Snapshot {
    std::size_t live;
    std::size_t peak;
    std::size_t allocated;
    std::size_t freed;
};

Snapshot snapshot() {
    return {live_bytes.load(), peak_bytes.load(), allocations.load(), deallocations.load()};
}

void* allocate(std::size_t bytes, std::size_t alignment) {
    alignment = std::max(alignment, alignof(Allocation));
    const auto payload = std::max<std::size_t>(bytes, 1);
    const auto overhead = sizeof(Allocation) + alignment - 1;
    if (payload > std::numeric_limits<std::size_t>::max() - overhead) {
        throw std::bad_alloc();
    }
    auto* raw = static_cast<unsigned char*>(std::malloc(payload + overhead));
    if (!raw) {
        throw std::bad_alloc();
    }
    void* aligned = raw + sizeof(Allocation);
    auto space = payload + alignment - 1;
    std::align(alignment, payload, aligned, space);
    new (static_cast<unsigned char*>(aligned) - sizeof(Allocation)) Allocation{raw, bytes};
    ++allocations;
    const auto now = live_bytes.fetch_add(bytes) + bytes;
    auto previous_peak = peak_bytes.load();
    while (now > previous_peak && !peak_bytes.compare_exchange_weak(previous_peak, now)) {
    }
    return aligned;
}

void release(void* pointer) noexcept {
    if (pointer) {
        const auto* header = reinterpret_cast<Allocation*>(
            static_cast<unsigned char*>(pointer) - sizeof(Allocation));
        ++deallocations;
        live_bytes.fetch_sub(header->bytes);
        std::free(header->original);
    }
}

}  // namespace

void* operator new(std::size_t bytes) { return allocate(bytes, alignof(std::max_align_t)); }
void* operator new[](std::size_t bytes) { return allocate(bytes, alignof(std::max_align_t)); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
    return allocate(bytes, static_cast<std::size_t>(alignment));
}
void* operator new[](std::size_t bytes, std::align_val_t alignment) {
    return allocate(bytes, static_cast<std::size_t>(alignment));
}
void operator delete(void* pointer) noexcept { release(pointer); }
void operator delete[](void* pointer) noexcept { release(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { release(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { release(pointer); }
void operator delete(void* pointer, std::align_val_t) noexcept { release(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { release(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { release(pointer); }
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept { release(pointer); }

namespace {

void require_unchanged(const Snapshot& before, const Snapshot& after) {
    REQUIRE(after.live == before.live);
    REQUIRE(after.allocated == before.allocated);
    REQUIRE(after.freed == before.freed);
}

std::size_t repeated_decodes() {
    const std::uint64_t check_offsets[]{0, 2, 2};
    const std::uint32_t check_columns[]{0, 1};
    const std::uint64_t observable_offsets[]{0, 1};
    const std::uint32_t observable_columns[]{1};
    const mero::CsrMatrixView checks{2, 2, check_offsets, check_columns, 2};
    const mero::CsrMatrixView observables{1, 2, observable_offsets, observable_columns, 1};
    const double prior[]{2.0, 1.0};
    const std::uint8_t short_syndrome[]{1, 0};
    const std::uint8_t capped_syndrome[]{1, 1};
    const std::uint8_t packed_syndromes[]{1, 3, 0};
    const std::uint64_t shot_ids[]{10, 11, 12};
    std::array<std::uint8_t, 3> predicted{};
    std::array<double, 3> weights{};
    std::array<std::uint32_t, 3> iterations{};
    std::array<std::uint8_t, 3> converged{};
    std::array<double, 6> marginals{};
    mero::Parameters parameters;
    parameters.max_iterations = 96;
    std::size_t owned_bytes = 0;
    const auto baseline = snapshot();
    {
        mero::Decoder decoder(checks, observables, prior, mero::PriorFormat::llr, parameters);
        owned_bytes = snapshot().live - baseline.live;
        REQUIRE(decoder.working_memory_bytes() == owned_bytes);
        const auto idle = snapshot();
        for (std::uint64_t shot = 0; shot < 64; ++shot) {
            const auto short_status = decoder.decode(short_syndrome, shot);
            REQUIRE(short_status.converged && short_status.iterations == 1);
            const auto capped_status = decoder.decode(capped_syndrome, shot);
            REQUIRE(!capped_status.converged && capped_status.iterations == parameters.max_iterations);
        }
        require_unchanged(idle, snapshot());
        for (int repetition = 0; repetition < 64; ++repetition) {
            decoder.decode_batch(3, packed_syndromes, shot_ids, true, true, predicted.data(),
                                 weights.data(), iterations.data(), converged.data(), marginals.data());
            REQUIRE(iterations == std::array<std::uint32_t, 3>{1, 96, 0});
            REQUIRE(converged == std::array<std::uint8_t, 3>{1, 0, 1});
        }
        require_unchanged(idle, snapshot());
    }
    REQUIRE(snapshot().live == baseline.live);
    REQUIRE(owned_bytes > 0);
    mero::Decoder exact_cap(checks, observables, prior, mero::PriorFormat::llr, parameters, owned_bytes);
    REQUIRE(exact_cap.working_memory_bytes() == owned_bytes);
    REQUIRE(mero_test::throws<std::length_error>([&] {
        mero::Decoder rejected(checks, observables, prior, mero::PriorFormat::llr, parameters,
                               owned_bytes - 1);
    }));
    return owned_bytes;
}

std::size_t sparse_capacity() {
    constexpr std::size_t m = 8'192;
    constexpr std::size_t n = 16'384;
    constexpr std::size_t k = 65;
    std::vector<std::uint64_t> check_offsets(m + 1);
    std::vector<std::uint32_t> check_columns(3 * m);
    for (std::size_t row = 0; row < m; ++row) {
        check_offsets[row] = 3 * row;
        check_columns[3 * row] = static_cast<std::uint32_t>(row);
        check_columns[3 * row + 1] = static_cast<std::uint32_t>(row + 1);
        check_columns[3 * row + 2] = static_cast<std::uint32_t>(row + 2);
    }
    check_offsets.back() = check_columns.size();
    std::array<std::uint64_t, k + 1> observable_offsets{};
    std::array<std::uint32_t, k> observable_columns{};
    for (std::size_t row = 0; row < k; ++row) {
        observable_offsets[row] = row;
        observable_columns[row] = static_cast<std::uint32_t>(row);
    }
    observable_offsets.back() = k;
    const mero::CsrMatrixView checks{m, n, check_offsets.data(), check_columns.data(), 3 * m};
    const mero::CsrMatrixView observables{k, n, observable_offsets.data(), observable_columns.data(), k};
    const std::vector<double> prior(n, 1.0);
    mero::Parameters parameters;
    const auto baseline = snapshot();
    peak_bytes.store(baseline.live);
    std::size_t owned_bytes = 0;
    {
        mero::Decoder decoder(checks, observables, prior.data(), mero::PriorFormat::llr, parameters);
        owned_bytes = snapshot().live - baseline.live;
        REQUIRE(decoder.working_memory_bytes() == owned_bytes);
        REQUIRE(decoder.graph().num_edges() == 3 * m);
        REQUIRE(decoder.graph().num_observables() == k);
        REQUIRE(decoder.graph().memory_bytes() == 8 * 3 * m + 8 * (m + n + k + 3) + 4 * k);
        // Logging and the small capacity-breakdown temporary fit in this allowance.
        REQUIRE(snapshot().peak - baseline.live <= owned_bytes + 4096);
    }
    REQUIRE(snapshot().live == baseline.live);

    auto invalid_shape = checks;
    invalid_shape.rows = std::numeric_limits<std::uint64_t>::max();
    invalid_shape.offsets = nullptr;
    REQUIRE(mero_test::throws<std::length_error>([&] {
        mero::Decoder rejected(invalid_shape, observables, prior.data(), mero::PriorFormat::llr,
                               parameters);
    }));
    parameters.memory.mean_window = std::numeric_limits<std::uint32_t>::max();
    const auto before_oversize = snapshot();
    peak_bytes.store(before_oversize.live);
    REQUIRE(mero_test::throws<std::length_error>([&] {
        mero::Decoder rejected(checks, observables, prior.data(), mero::PriorFormat::llr,
                               parameters, owned_bytes);
    }));
    REQUIRE(snapshot().live == before_oversize.live);
    REQUIRE(snapshot().peak - before_oversize.live <= 4096);
    return owned_bytes;
}

}  // namespace

int main() {
    return mero_test::run([] {
        const auto small = repeated_decodes();
        const auto sparse = sparse_capacity();
        std::cout << "small owned bytes=" << small << ", sparse owned bytes=" << sparse
                  << ", measured direct/batch decode allocations=0, deallocations=0\n";
    });
}
