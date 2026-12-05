"""Validate, run, resume, analyze, and archive the local sliding-window study."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path

THREAD_LIMITS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
)
for name in THREAD_LIMITS:
    os.environ[name] = "1"


def command(argv, log, *, cwd=None):
    with log.open("w", encoding="utf-8") as output:
        output.write("$ " + subprocess.list2cmdline(list(map(str, argv))) + "\n")
        output.flush()
        subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT, check=True, cwd=cwd)
    print(log, flush=True)


def validate(root, out, reference, native_build):
    from . import _sliding_native
    from .runner import file_digest, read_json, write_json

    out.mkdir(parents=True, exist_ok=True)
    ref = read_json(reference)
    expected = {"conformance": 1024, "independent_sanity": 4096, "wide": 64, "stride_tail": 64}
    if (ref["status"] != "PASS" or ref.get("native_extension", {}).get("sha256") != file_digest(_sliding_native.__file__)
            or any(ref["stages"][k]["sample_size"] != v or ref["stages"][k]["mismatched_pairs"]
                   or not ref["stages"][k].get("native_replayed_windows")
                   for k, v in expected.items())):
        raise ValueError("Reference conformance receipt is incomplete")
    native_trace = Path(root) / "tests/fixtures/kernel_source_trace.txt"
    if not native_trace.is_file():
        raise ValueError("Missing independent source-derived fixture")
    subprocess.run(["cmake", "--build", native_build, "--parallel", "2"], check=True)
    command(["ctest", "--test-dir", native_build, "--output-on-failure"], out / "native_tests.log")
    command([sys.executable, "-m", "pytest", "-q", "tests/python"], out / "python_tests.log", cwd=root)
    report = {
        "passed": True, "reference_receipt": str(reference), "reference_sha256": file_digest(reference),
        "native_source_fixture_sha256": file_digest(native_trace), "native_sha256": file_digest(_sliding_native.__file__),
        "native_tests_sha256": file_digest(out / "native_tests.log"),
        "python_tests_sha256": file_digest(out / "python_tests.log"),
    }
    write_json(out / "validation_gate.json", report)
    return 0


def archive(root, out, destination):
    from .runner import file_digest

    explicit = ("AGENTS.md", "STATUS.md", "README.md", "SOURCE_MANIFEST.json",
                "THIRD_PARTY_NOTICES.md", "CMakeLists.txt", "pyproject.toml")
    folders = ("src", "cpp", "docs", "tests", "configs", "specs", "provenance", "scripts")
    files = [(root / f, f) for f in explicit if (root / f).is_file()]
    for folder in folders:
        files.extend((p, p.relative_to(root).as_posix()) for p in sorted((root / folder).rglob("*"))
                     if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".so"))
    for stage in ("reference", "optimized_gate", "smoke", "pilot", "main", "diagnostics", "report"):
        directory = out / stage
        if not directory.is_dir():
            continue
        for p in sorted(directory.rglob("*")):
            if p.is_file() and not {"upstream", "native_package"}.intersection(p.parts) and p.suffix not in (".so", ".pyc") and not p.name.startswith("."):
                files.append((p, "outputs/" + p.relative_to(out).as_posix()))
    if (out / "validation_gate.json").is_file():
        files.append((out/"validation_gate.json", "outputs/validation_gate.json"))
    for name in ("native_tests.log", "python_tests.log", "smoke_and_pilot.log", "optimized_validation.log"):
        if (out/name).is_file():
            files.append((out/name, "outputs/" + name))
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as bundle:
        for path, member in files:
            bundle.write(path, member)
        bundle.writestr("SHA256SUMS", "".join(f"{file_digest(p)}  {name}\n" for p, name in files))
    temporary.replace(destination)
    print(destination)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Independent experiment source directory")
    parser.add_argument("--outputs", type=Path, help="Run root, default ROOT/outputs")
    sub = parser.add_subparsers(dest="command", required=True)
    ref = sub.add_parser("reference", help="Run the pinned Gong BB72 conformance and sanity check")
    ref.add_argument("--source", type=Path, required=True)
    ref.add_argument("--workers", type=int, default=3)
    gate = sub.add_parser("validate", help="Run native and Python tests and accept the reference gate")
    gate.add_argument("--reference-receipt", type=Path)
    gate.add_argument("--native-build", type=Path)
    run_parser = sub.add_parser("run", help="Run or resume deterministic stages")
    run_parser.add_argument("stage", choices=("smoke", "pilot", "main", "diagnostics", "all"))
    run_parser.add_argument("--cpus", type=int, choices=range(1, 9), default=8)
    run_parser.add_argument("--microbatch", type=int, default=32)
    run_parser.add_argument("--workers", type=int, choices=range(1, 9),
                            help="Enable a reserved native worker per CPU slot after measuring coordinator cost")
    run_parser.add_argument("--ram-gib", type=float)
    run_parser.add_argument("--walltime-hours", type=float,
                            help="Stop submitting blocks at this limit, then drain active blocks")
    run_parser.add_argument("--max-new-blocks", type=int,
                            help="Checkpoint after this many new source blocks; preserves target and identities")
    analyze_parser = sub.add_parser("analyze", help="Recount and plot all committed prefixes")
    analyze_parser.add_argument("--output", type=Path)
    archive_parser = sub.add_parser("archive", help="Package code, inputs, compact results, reports and figures")
    archive_parser.add_argument("--zip", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not (root / "configs/main_bb144.yaml").is_file():
        parser.error("--root must identify experiments/sliding_window_state_reuse")
    out = (args.outputs or root / "outputs").resolve()
    if args.command == "reference":
        from .reference_harness import main as reference_main
        return reference_main(["--source", str(args.source.resolve()), "--output",
                               str(out / "reference/gate"), "--workers", str(args.workers),
                               "--native-plan"])
    if args.command == "validate":
        return validate(root, out, args.reference_receipt or out / "reference/gate/reference_receipt.json",
                        args.native_build or root / ".build/validation")
    if args.command == "analyze":
        from .analysis import analyze
        analyze(out, (args.output or out / "report").resolve())
        return 0
    if args.command == "archive":
        return archive(root, out, (args.zip or out / "reproduction.zip").resolve())

    from time import monotonic
    from .runner import run, specifications
    if args.walltime_hours is not None and args.walltime_hours <= 0:
        parser.error("walltime-hours must be positive")
    if args.max_new_blocks is not None and args.max_new_blocks < 1:
        parser.error("max-new-blocks must be positive")
    stages = ("smoke", "pilot", "main", "diagnostics") if args.stage == "all" else (args.stage,)
    start = monotonic()
    for stage in stages:
        remaining = (None if args.walltime_hours is None else
                     args.walltime_hours * 3600 - (monotonic() - start))
        if remaining is not None and remaining <= 0:
            return 130
        prefix = run(root, out, stage, cpus=args.cpus, microbatch=args.microbatch,
                     ram_gib=args.ram_gib, wall_seconds=remaining, max_new_blocks=args.max_new_blocks,
                     requested_workers=args.workers)
        target = specifications(root, stage)[1]
        if prefix < target:
            print(f"{stage}: checkpoint at {prefix}/{target}; resume with the same command", flush=True)
            return 0 if args.max_new_blocks is not None else 130
        if stage == "pilot":
            from .runner import read_json
            cpu = read_json(out / "pilot/resource_summary.json")["worker_cpu_seconds"]
            print(f"Pilot {cpu:.3f} worker CPU seconds; native primary projection "
                  f"{cpu * float(specifications(root, 'main')[1]) / target / (args.workers or max(1,args.cpus-1)) / 3600:.2f} "
                  "wall hours at full worker utilization", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
