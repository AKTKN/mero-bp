#!/usr/bin/env python3
"""Build a locked MERO and native-simulator wheelhouse from Git objects."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def git(checkout: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(checkout), *args], text=True,
    ).strip()


def archive(checkout: Path, revision: str, target: Path) -> None:
    target.mkdir()
    with subprocess.Popen(
        ["git", "-C", str(checkout), "archive", revision], stdout=subprocess.PIPE,
    ) as process:
        with tarfile.open(fileobj=process.stdout, mode="r|*") as source:
            source.extractall(target, filter="data")
        if process.wait():
            raise RuntimeError(f"Unable to extract Git revision {revision}")


def package_files(wheel: Path, package: str) -> tuple[str, dict]:
    with zipfile.ZipFile(wheel) as source:
        files = {
            name.removeprefix(package + "/"): hashlib.sha256(source.read(name)).hexdigest()
            for name in source.namelist()
            if name.startswith(package + "/") and Path(name).suffix in (".py", ".so", ".pyd")
        }
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest(), files


def build(mero_revision: str, simulator_checkout: Path, output: Path, jobs: int) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty wheelhouse directory")
    revision = git(ROOT, "rev-parse", "--verify", f"{mero_revision}^{{commit}}")
    lock = json.loads(git(ROOT, "show", f"{revision}:configs/upstream_lock.json"))
    simulator_revision = lock["commit"]
    if git(simulator_checkout, "rev-parse", "--verify", f"{simulator_revision}^{{commit}}") != simulator_revision:
        raise ValueError("The locked simulator commit is unavailable locally")
    with tempfile.TemporaryDirectory(prefix="mero-wheelhouse-") as temp:
        temp = Path(temp)
        mero, sim = temp / "mero", temp / "simulator"
        archive(ROOT, revision, mero)
        archive(simulator_checkout, simulator_revision, sim)
        env = {**os.environ, "CMAKE_BUILD_PARALLEL_LEVEL": str(jobs)}
        for checkout, pin, source in ((ROOT, revision, mero), (simulator_checkout, simulator_revision, sim)):
            env["SOURCE_DATE_EPOCH"] = git(checkout, "show", "-s", "--format=%ct", pin)
            subprocess.run(
                [sys.executable, "-m", "build", "--wheel", "--no-isolation",
                 "--outdir", str(output), str(source)],
                check=True, env=env,
            )
        (mero_wheel,) = output.glob("mero_bp-*.whl")
        (sim_wheel,) = output.glob("qec_decoder_sim-*.whl")
        subprocess.run(
            [sys.executable, "-m", "pip", "wheel", "--wheel-dir", str(output),
             "--constraint", str(mero / "requirements" / "development.lock"),
             f"{mero_wheel}[plot]", f"{sim_wheel}[benchmark,analysis]"],
            check=True, env=env,
        )

    mero_digest, mero_files = package_files(mero_wheel, "mero_bp")
    sim_digest, _ = package_files(sim_wheel, "qec_decoder_sim")
    compiler = os.environ.get("CXX", "c++")
    receipt = {
        "schema_version": 1,
        "mero_git_commit": revision,
        "simulator_commit": simulator_revision,
        "mero_package_sha256": mero_digest,
        "simulator_package_sha256": sim_digest,
        "mero_wheel_sha256": sha256(mero_wheel),
        "simulator_wheel_sha256": sha256(sim_wheel),
        "native_binaries": {
            name: digest for name, digest in mero_files.items() if name.endswith((".so", ".pyd"))
        },
        "python": platform.python_version(),
        "python_abi": sys.implementation.cache_tag,
        "platform": platform.platform(),
        "libc": list(platform.libc_ver()),
        "compiler": subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
        "cxx": "C++17, Release, strict floating point, IPO when supported, no FMA contraction",
        "cxxflags_environment": os.environ.get("CXXFLAGS", ""),
        "host_specific_isa_flags_added_by_mero": False,
        "wheels": {wheel.name: sha256(wheel) for wheel in sorted(output.glob("*.whl"))},
    }
    (output / "mero_deployment.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    (output / "SHA256SUMS").write_text(
        "".join(f"{checksum}  {name}\n" for name, checksum in receipt["wheels"].items()),
    )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=2)
    args = parser.parse_args()
    build(args.revision, args.simulator_checkout.resolve(), args.output.resolve(), args.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
