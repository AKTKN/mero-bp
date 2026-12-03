"""Pass data-only conformance fixtures to the standalone C++ test executable."""

import argparse
import ast
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import zipfile


def npy_values(archive, name, dtype, shape):
    data = archive.read(f"{name}.npy")
    if data[:8] != b"\x93NUMPY\x01\x00":
        raise ValueError(f"Unexpected NPY version for {name}")
    header_end = 10 + int.from_bytes(data[8:10], "little")
    dtype_name, dtype_code = dtype
    expected_header = {"descr": dtype_name, "fortran_order": False, "shape": shape}
    if ast.literal_eval(data[10:header_end].decode("ascii").strip()) != expected_header:
        raise ValueError(f"Unexpected NPY metadata for {name}")
    values = tuple(value for (value,) in struct.iter_unpack("<" + dtype_code, data[header_end:]))
    if len(values) != math.prod(shape):
        raise ValueError(f"Unexpected NPY size for {name}")
    return values


I32 = ("<i4", "i")
I64 = ("<i8", "q")
U64 = ("<u8", "Q")
U8 = ("|u1", "B")
BOOL = ("|b1", "B")
F64 = ("<f8", "d")


def csr(matrix):
    offsets = [0]
    columns = []
    for row in matrix:
        columns.extend(index for index, bit in enumerate(row) if bit)
        offsets.append(len(columns))
    return offsets, columns


def write_lines(stream, *rows):
    for row in rows:
        print(*row, file=stream)


def write_case(stream, name, graph, cap, seed, checks, observables, prior, shots):
    write_lines(stream, (name, *graph, cap, seed, len(shots), len(checks[1]), len(observables[1])),
                *checks, *observables, prior)
    for key, iterations, converged, residual, syndrome, hard, prediction, marginal in shots:
        write_lines(stream, (key, iterations, int(converged), residual),
                    syndrome, hard, prediction, marginal)


def write_tiny(stream, directory):
    fixture = json.loads((directory / "tiny_golden_cases.json").read_text(encoding="utf-8"))
    cases = fixture["decode_units"]
    write_lines(stream, (len(cases),))
    for case in cases:
        checks = case["H"]
        observables = case["O"]
        prior = case["prior_llr"]
        hard = case["expected_correction"]
        syndrome = case["syndrome"]
        residual = sum(sum(a * b for a, b in zip(row, hard)) % 2 != bit
                       for row, bit in zip(checks, syndrome))
        shot = (case.get("shot_id", 0), case["expected_iterations"], case["expected_converged"],
                residual, syndrome, hard, case["expected_prediction"], case["expected_marginal"])
        write_case(stream, case["name"], (len(checks), len(prior), len(observables)),
                   case["max_iterations"], 2026120101, csr(checks), csr(observables), prior, [shot])


def one_row(values, index, width):
    return values[index * width:(index + 1) * width]


def unpack_row(packed, index, bits):
    row = one_row(packed, index, (bits + 7) // 8)
    return [(row[column // 8] >> (column % 8)) & 1 for column in range(bits)]


def write_historical(stream, directory, tier):
    with zipfile.ZipFile(directory / "bb144_graph.npz") as graph:
        check_count, variable_count, observable_count = (
            npy_values(graph, f"num_{dimension}", I64, ())[0]
            for dimension in ("checks", "variables", "observables")
        )
        checks = (npy_values(graph, "check_indptr", I32, (check_count + 1,)),
                  npy_values(graph, "check_indices", I32, (30672,)))
        observables = (npy_values(graph, "observable_indptr", I32, (observable_count + 1,)),
                       npy_values(graph, "observable_indices", I32, (13896,)))
        prior = npy_values(graph, "prior_llr", F64, (variable_count,))

    with zipfile.ZipFile(directory / "bb144_shots.npz") as samples:
        cap = npy_values(samples, "max_iterations", I32, ())[0]
        seed = npy_values(samples, "seed", U64, ())[0]
        shot_ids = npy_values(samples, "shot_ids", U64, (5,))
        iteration_counts = npy_values(samples, "expected_iterations", I32, (5,))
        convergence = npy_values(samples, "expected_converged", BOOL, (5,))
        residuals = npy_values(samples, "expected_residual_weight", I32, (5,))
        syndromes = npy_values(samples, "syndromes_packed", U8, (5, (check_count + 7) // 8))
        corrections = npy_values(samples, "expected_corrections_packed", U8,
                                 (5, (variable_count + 7) // 8))
        predictions = npy_values(samples, "expected_predictions_packed", U8,
                                 (5, (observable_count + 7) // 8))
        marginals = npy_values(samples, "expected_final_marginals", F64, (5, variable_count))
        # Truth is evaluation-only and is never read by this decoder test.
        selected = [0] if tier == "early" else range(5)
        shots = [(shot_ids[i], iteration_counts[i], convergence[i], residuals[i],
                  unpack_row(syndromes, i, check_count), unpack_row(corrections, i, variable_count),
                  unpack_row(predictions, i, observable_count), one_row(marginals, i, variable_count))
                 for i in selected]

    write_lines(stream, (1,))
    write_case(stream, "bb144", (check_count, variable_count, observable_count), cap, seed,
               checks, observables, prior, shots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("fixture_directory", type=Path)
    parser.add_argument("--tier", choices=("tiny", "early", "historical"), required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="mero-core-fixtures-") as scratch:
        prepared = Path(scratch) / "fixtures.txt"
        with prepared.open("w", encoding="ascii") as output:
            if args.tier == "tiny":
                write_tiny(output, args.fixture_directory)
            else:
                write_historical(output, args.fixture_directory, args.tier)
        subprocess.run([args.executable.resolve(), prepared], check=True)


if __name__ == "__main__":
    main()
