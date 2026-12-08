"""Compare the compiled kernel against an independent scalar reference."""

import itertools
from pathlib import Path
import sys

import numpy as np

import reference

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from _integer_relay_bp import Decoder


def decoder(rows, probabilities, config):
    indptr = np.cumsum([0, *(len(row) for row in rows)], dtype=np.uint64)
    indices = np.array(list(itertools.chain.from_iterable(rows)), dtype=np.uint32)
    return Decoder(indptr, indices, np.array(probabilities), config)


def check_iteration_states():
    rows = [[0, 1, 2], [0, 2, 3], [], [4], [1, 3], [0, 2, 3, 4]]
    probabilities = [0.05, 0.05, 0.15, 0.0, 0.49, 0.5]
    scenarios = [(3, 2, 1), (4, 3, 2), (2, 4, 1)]
    cases = 0
    for (first, after, legs), bits, product, (sample, scale, alphabet), shot in itertools.product(
        scenarios, range(1, 7), ("reduced", "exact"),
        (("discrete", 8, [10, 9, 8, 7, 6, 5, 4, 3]),
         ("discrete", 8, [8]),
         ("discrete", 4, [5, 2]), ("rounded_continuous", 8, []),
         ("discrete", 8, [0, 16])),
        (0, 0xFFFFFFFFFFFFFFFF),
    ):
        options = dict(
            magnitude_bits=bits, llr_scale=min(2.0, (2**bits - 1) / 7.5),
            memory_product=product, memory_sampling=sample, memory_scale=scale, beta_alphabet=alphabet,
            initial_leg_iterations=first, subsequent_leg_iterations=after, maximum_subsequent_legs=legs,
            seed=165836,
        )
        native = decoder(rows, probabilities, options)
        target = [1, first % 2, 1, 1, after % 2, 0]
        work = first + legs * after
        expected = reference.decode(rows, probabilities, target, shot, options, work)
        output = native.diagnose(target, shot, cap=work, include_states=True, force=True)
        assert output["iterations"] == work
        assert len(expected) == len(output["trajectory"]) == work
        for wanted, actual in zip(expected, output["trajectory"]):
            for key, value in wanted.items():
                assert actual[key] == value, (bits, sample, product, shot, actual, wanted)
        assert output["unsatisfied_check_support"] == expected[-1]["unsatisfied_check_support"]
        telemetry = output["diagnostics"]
        assert sum(telemetry["c2v_occupancy"]) == telemetry["edge_updates"]
        assert sum(telemetry["v2c_occupancy"]) == telemetry["edge_updates"]
        assert sum(telemetry["beta_counts"].values()) == len(probabilities) * (legs + 1)
        cases += work
    return cases


def check_first_solution_and_sharding():
    from concurrent.futures import ThreadPoolExecutor

    rows = [[0, 1], [1, 2], [0, 2, 3], [0, 2, 3]]
    probabilities = [0.05, 0.25, 0.05, 0.15]
    samples = np.array(list(itertools.product(range(2), repeat=len(rows))), dtype=np.uint8)
    shot_ids = np.arange(len(samples), dtype=np.uint64) * np.uint64(313)
    rng = np.random.default_rng(37)
    order = rng.permutation(len(samples))
    comparisons = 0
    for bits, (arithmetic, sampling) in itertools.product(
        range(1, 7), (("integer", "discrete"), ("float", "discrete"), ("float", "continuous")),
    ):
        d = decoder(rows, probabilities, dict(
            arithmetic=arithmetic, memory_sampling=sampling, magnitude_bits=bits,
            initial_leg_iterations=5, subsequent_leg_iterations=6, maximum_subsequent_legs=4,
        ))
        once = d.decode_batch(samples, shot_ids)
        with ThreadPoolExecutor(max_workers=3) as pool:
            batches = list(pool.map(lambda index: d.decode_batch(samples[index], shot_ids[index]),
                                    np.array_split(order, 5)))
        for array, parts in zip(once, zip(*batches)):
            np.testing.assert_array_equal(array[order], np.concatenate(parts))
        timed = d.decode_batch_timed(samples, shot_ids)
        for baseline, actual in zip(once, timed[:4]):
            np.testing.assert_array_equal(actual, baseline)
        assert timed[4].shape == (len(samples),)
        unskipped = d.decode_batch_timed(samples, shot_ids, skip_cycles=False)
        for baseline, actual in zip(once, unskipped[:4]):
            np.testing.assert_array_equal(actual, baseline)
        np.testing.assert_array_equal(unskipped[5], unskipped[1])
        assert np.all(timed[5] <= timed[1])
        for target, shot, correction, n, leg, unsatisfied in zip(samples, shot_ids, *once):
            actual = d.diagnose(target, shot)
            np.testing.assert_array_equal(actual["correction"], correction)
            assert (actual["iterations"], actual["leg"], actual["unsatisfied"]) == (n, leg, unsatisfied)
            counts = [int(sum(correction[i] for i in row) % 2 != bit)
                      for row, bit in zip(rows, target)]
            assert sum(counts) == unsatisfied
            if unsatisfied:
                assert n == 29
            assert all(row["number_of_unsatisfied_checks"] != 0 for row in actual["trajectory"][:-1])
            comparisons += 1
    return comparisons


def check_edge_cases():
    d = decoder([[]], [0.5], dict(initial_leg_iterations=1, maximum_subsequent_legs=0))
    assert d.diagnose([0], 1)["correction"] == [1]
    assert d.diagnose([0], 1)["iterations"] == 1
    assert d.diagnose([0], 1, include_trajectory=False)["trajectory"] == []
    assert d.diagnose([0], 1, include_trajectory=False)["diagnostics"]["variable_updates"] == 1
    d = decoder([[]], [0.5], dict(zero_syndrome_shortcut=True))
    assert d.diagnose([0], 1)["correction"] == [0]
    assert d.diagnose([0], 1)["iterations"] == 0
    # With fixed priors and an impossible degree-zero check, the state repeats
    # and skipping must retain the final correction, budget and residual.
    d = decoder([[]], [0.05], {})
    optimized = d.decode_batch_timed([[1]], [1])
    full = d.diagnose([1], 1, cap=18080, include_trajectory=False)
    assert optimized[1][0] == full["iterations"] == 18080
    assert optimized[2][0] == full["leg"] == 301
    assert optimized[3][0] == full["unsatisfied"] == 1
    assert optimized[5][0] < optimized[1][0]
    np.testing.assert_array_equal(optimized[0][0], full["correction"])
    d = decoder([[]], [], {})
    assert d.diagnose([0], 1)["correction"] == []
    for make in (
        lambda: decoder([[0, 0]], [0.0], {}),
        lambda: decoder([[1]], [0.0], {}),
        lambda: decoder([[0]], [0.6], {}),
        lambda: decoder([[0]], [0.2], {"memory_scale": 3}),
        lambda: decoder([[0]], [0.2], {"arithmetic": "integer", "memory_sampling": "continuous"}),
        lambda: decoder([[0]], [0.2], {}).diagnose([2], 1),
    ):
        try:
            make()
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError("Invalid input accepted")


if __name__ == "__main__":
    states = check_iteration_states()
    comparisons = check_first_solution_and_sharding()
    check_edge_cases()
    print(f"Compared {states} scalar states and {comparisons} first-solution and sharding records")
