#!/usr/bin/env python3
"""Audit the exact author sources, published CSVs, and optional native decoder probes."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import subprocess
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parents[1]
PAPER_DATA = Path("simulation_results/paper_data")
PAPER_DECODERS = ("PriorTilt_3phase", "RelayBP", "BeamSearch32")


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")


def git_file(checkout, path):
    """Read the committed author artifact even when the checkout has local edits."""
    return subprocess.check_output(
        ["git", "-C", str(checkout), "show", f"HEAD:{path.as_posix()}"],
    ).decode("utf-8")


def source_revision(checkout):
    return subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def assignment(tree, name):
    for statement in tree.body:
        if isinstance(statement, ast.AnnAssign):
            targets = [statement.target]
        elif isinstance(statement, ast.Assign):
            targets = statement.targets
        else:
            continue
        if any(isinstance(target, ast.Name) and target.id == name for target in targets):
            return statement.value
    raise ValueError(f"Missing author assignment {name}")


def beam_preset(beam_source):
    sinter = ast.parse(git_file(beam_source, Path("sinter_beamsearch.py")))
    decoder = next(
        node for node in sinter.body
        if isinstance(node, ast.ClassDef) and node.name == "SinterDecoder_BeamSearch"
    )
    init = next(
        node for node in decoder.body if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    defaults = {
        parameter.arg: ast.literal_eval(value)
        for parameter, value in zip(init.args.args[1:], init.args.defaults, strict=True)
    }
    simulation = ast.parse(git_file(beam_source, Path("simulation_functions.py")))
    preset_table = assignment(simulation, "decoder_dictionary")
    preset = next(
        value for key, value in zip(preset_table.keys, preset_table.values, strict=True)
        if ast.literal_eval(key) == "beam32_340iters"
    )
    return defaults | {keyword.arg: ast.literal_eval(keyword.value) for keyword in preset.keywords}


def csv_parameters(fixture, code, p):
    prior = fixture["prior_tilt_common"]
    schedule = fixture["schedules"][code][p]
    relay = fixture["relay_common"] | fixture["relay"][code]
    gamma_lb, gamma_ub = relay["gamma_dist_interval"]
    return {
        "PriorTilt_3phase": {
            "initial_iters": prior["initial_iters"],
            "round_len": prior["round_len"],
            "max_rounds": prior["max_rounds"],
            "num_results": 1,
            "schedule": {"ends": schedule["ends"], "phases": schedule["phases"]},
        },
        "RelayBP": {
            "initial_gamma": relay["gamma0"],
            "gamma_lb": gamma_lb,
            "gamma_ub": gamma_ub,
            "initial_iters": relay["pre_iter"],
            "iters_per_round": relay["set_max_iter"],
            "max_rounds": 1 + relay["num_sets"],
        },
        "BeamSearch32": {
            key: value for key, value in fixture["beam"].items() if key != "num_results"
        },
    }


def check_paper_data(source, fixture, cycles):
    figure_csv = git_file(source, PAPER_DATA / "paper_figure_data.csv")
    figure_rows = {}
    for row in csv.DictReader(figure_csv.splitlines()):
        key = (row["code"].lower(), row["p"], row["basis"], row["decoder"])
        check(key in figure_rows, False, f"duplicate figure row {key}")
        figure_rows[key] = row

    count = 0
    for code, schedules in fixture["schedules"].items():
        expected = {(p, basis) for p in schedules for basis in ("x", "z")}
        for decoder in PAPER_DECODERS:
            observed = set()
            path = PAPER_DATA / f"{code.upper()}_{decoder}.csv"
            for row in csv.DictReader(git_file(source, path).splitlines()):
                metadata = json.loads(row["json_metadata"], parse_float=Decimal)
                p, basis = str(metadata["p_CNOT"]), metadata["x_or_z"]
                label = f"{code} {p} {basis} {decoder}"
                check(metadata["code"], code.upper(), label)
                check(metadata["syndrome_rounds"], cycles[code], label)
                check(row["decoder"], decoder, label)
                check((p, basis) in observed, False, f"duplicate {label}")
                observed.add((p, basis))
                proposed = csv_parameters(fixture, code, p)[decoder]
                check(json.loads(row["decoder_params"]), proposed, label)
                shots, errors = int(row["shots"]), int(row["errors"])
                check(shots > 0 and 0 <= errors <= shots, True, f"{label} counts")
                check(int(row["discards"]), 0, f"{label} discards")
                reference = figure_rows.pop((code, p, basis, decoder))
                check(int(reference["syndrome_rounds"]), cycles[code], f"{label} figure cycles")
                check(int(reference["shots"]), shots, f"{label} figure shots")
                check(int(reference["errors"]), errors, f"{label} figure errors")
                check(
                    float(reference["ler_per_cycle"]), errors / shots / cycles[code], f"{label} LER"
                )
                check(
                    float(reference["ler_err_1sigma"]),
                    math.sqrt(max(errors, 1)) / shots / cycles[code],
                    f"{label} reference one-sigma",
                )
                count += 1
            check(observed, expected, str(path))
    check(figure_rows, {}, "unreviewed figure rows")
    check(count, 78, "published row count")
    return count


def check_sources(author_source, beam_source, fixture):
    provenance = fixture["provenance"]
    check(source_revision(author_source), provenance["prior_tilt_revision"], "PriorTilt revision")
    check(source_revision(beam_source), provenance["beamsearch_revision"], "BeamSearch revision")
    author = ast.parse(git_file(author_source, Path("priortilt/params.py")))
    author_schedules = ast.literal_eval(assignment(author, "THREE_PHASE_SCHEDULES"))
    exact = {
        code.lower(): {
            str(p): schedule | {"optimized_at": str(schedule["optimized_at"])}
            for p, schedule in schedules.items()
        }
        for code, schedules in author_schedules.items()
    }
    check(fixture["schedules"], exact, "full-precision PriorTilt schedules")
    common = fixture["prior_tilt_common"]
    for name in ("initial_iters", "round_len", "max_rounds"):
        check(common[name], ast.literal_eval(assignment(author, f"DEFAULT_{name.upper()}")), name)
    check(fixture["beam"], beam_preset(beam_source), "upstream beam32_340iters preset")
    code_table = ast.literal_eval(assignment(author, "CODES"))
    cycles = {code.lower(): code_info[1] for code, code_info in code_table.items()}
    return check_paper_data(author_source, fixture, cycles)


def check_native_schedule(fixture):
    import numpy as np
    from priortilt_rs import PriorTiltDecoder
    from scipy.sparse import csr_matrix

    check(version("priortilt-rs"), "1.0.0", "native PriorTilt wheel")
    matrix = csr_matrix([[1, 1], [0, 0]], dtype=np.uint8)
    priors = np.array([0.1, 0.2])
    impossible = np.array([0, 1], dtype=np.uint8)
    timing = fixture["prior_tilt_common"]
    count = 0
    for code, schedules in fixture["schedules"].items():
        for p, schedule in schedules.items():
            b1, b2 = schedule["ends"]
            ends = np.array([b1, b2], dtype=np.int64)
            offsets = np.zeros(3)
            for phase, (start, stop) in enumerate(zip((0, b1, b2), (b1, b2, 3000), strict=True)):
                threshold = np.zeros(3)
                threshold[phase] = 1e6
                for cap in (1, b1, b1 + 1, b2, b2 + 1, 2999, 3000):
                    decoder = PriorTiltDecoder(
                        matrix, priors, initial_iters=timing["initial_iters"],
                        round_len=timing["round_len"], max_rounds=cap, seed=17,
                    )
                    decoder.set_round_schedule(ends, offsets, offsets, offsets, threshold)
                    correction = decoder.decode(impossible)
                    label = f"{code} p={p} phase={phase + 1} cap={cap}"
                    eligible = 2 * max(0, min(cap, stop) - start)
                    check(decoder.offset_statistics(), (eligible, 2 * cap, cap), label)
                    check((decoder.rounds, decoder.iterations), (cap, 60 + 6 * cap), label)
                    check((decoder.converge, correction.tolist()), (False, [0, 0]), label)
                    count += 1
    return count


def check_native_relay(fixture):
    import numpy as np
    from relay_bp import RelayDecoderF64
    from scipy.sparse import csr_matrix

    check(version("relay-bp"), "0.3.0", "native Relay wheel")
    checks = np.ones((3, 2), dtype=np.uint8)
    priors = np.array([0.1, 0.1])
    matrix = csr_matrix(checks)
    syndromes = np.array(
        [[1, 1, 1], [1, 0, 0], [0, 0, 0], [1, 1, 1], [1, 0, 0]], dtype=np.uint8
    )
    first_stops = {"bb144": 86, "bb70": 88, "gb102": 89}
    for code, gamma in fixture["relay"].items():
        native = fixture["relay_common"] | gamma
        check(native.pop("implementation"), "RelayDecoderF64", "native Relay class")
        native["gamma_dist_interval"] = tuple(native["gamma_dist_interval"])
        fresh = [RelayDecoderF64(matrix, priors, **native).decode_detailed(s) for s in syndromes]
        engine = RelayDecoderF64(matrix, priors, **native)
        batch = engine.decode_detailed_batch(syndromes)
        reverse = engine.decode_detailed_batch(np.ascontiguousarray(syndromes[::-1]))[::-1]
        chunked = engine.decode_detailed_batch(syndromes[:2])
        chunked += engine.decode_detailed_batch(syndromes[2:])
        for index, expected in enumerate(fresh):
            parity = (checks @ expected.decoding) % 2
            check(expected.success, np.array_equal(parity, syndromes[index]), "independent Relay parity")
            check(expected.decoded_detectors.tolist(), parity.tolist(), "native Relay parity")
            for result in (batch[index], reverse[index], chunked[index]):
                check(result.decoding.tolist(), expected.decoding.tolist(), "Relay batch correction")
                check(
                    result.posterior_ratios.tolist(),
                    expected.posterior_ratios.tolist(),
                    "Relay posterior reset",
                )
                check(
                    (result.success, result.iterations),
                    (expected.success, expected.iterations),
                    "Relay counters",
                )

        other_seed = RelayDecoderF64(matrix, priors, **(native | {"seed": 1}))
        seeded = other_seed.decode_detailed(syndromes[0])
        check(tuple(result.iterations for result in fresh[:3]), (first_stops[code], 18080, 1), code)
        check((fresh[0].success, fresh[0].decoding.tolist()), (True, [1, 0]), f"{code} seed 0")
        check((seeded.success, seeded.iterations, seeded.decoding.tolist()), (True, 84, [0, 1]), f"{code} seed 1")
    return len(fixture["relay"]) * len(syndromes)


def check_native_beam(fixture):
    import numpy as np
    from qec_decoder_sim.decoders.adapters._beamsearch_upstream_process import BeamSearchProcess
    from scipy.sparse import csr_matrix

    check(version("beam-search-decoder"), "0.1.0+upstream.5100dc0", "native BeamSearch wheel")
    checks = np.array([[1, 1, 0], [0, 1, 1], [0, 1, 0]], dtype=np.uint8)
    priors = np.array([0.12, 0.1, 0.09])
    matrix = csr_matrix(checks)
    syndromes = np.array(
        [[1, 1, 1], [1, 0, 0], [0, 0, 0], [1, 1, 1], [0, 1, 0], [0, 0, 1]],
        dtype=np.bool_,
    )
    worker = BeamSearchProcess(matrix, priors, fixture["beam"], 512 * 1024**2)
    order = (1, 0, 3, 4, 2, 5, 4, 0)
    try:
        for index in order:
            syndrome = syndromes[index]
            s0, s1, s2 = map(int, syndrome)
            # The third check determines bit 1, then the first two checks fix the other bits.
            expected = [s0 ^ s2, s2, s1 ^ s2]
            check(list(worker.decode(syndrome)), expected, "BeamSearch sidecar correction")
    finally:
        worker._close()
    return len(order)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--author-source", type=Path, required=True, help="Pinned PriorTiltDecoder Git checkout"
    )
    parser.add_argument(
        "--beam-source", type=Path, required=True, help="Pinned BeamSearchDecoder Git checkout"
    )
    parser.add_argument(
        "--native", action="store_true", help="Also run bounded toy probes of the installed wheels"
    )
    args = parser.parse_args()
    fixture = json.loads((BENCHMARK / "paper_parameters.json").read_text(encoding="utf-8"))
    rows = check_sources(args.author_source, args.beam_source, fixture)
    print(f"{rows} published rows verified with exact schedules, preset and figure statistics")
    if args.native:
        for variable in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS",
        ):
            os.environ[variable] = "1"
        print(f"{check_native_schedule(fixture)} native PriorTilt phase boundary decodes verified")
        print(f"{check_native_relay(fixture)} native Relay seed and batch invariance cases verified")
        print(f"{check_native_beam(fixture)} native BeamSearch sidecar corrections verified")


if __name__ == "__main__":
    main()
