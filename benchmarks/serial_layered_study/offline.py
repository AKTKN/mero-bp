"""Run the study from a pinned, unpacked wheel without touching the active environment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import runpy
import sys
import zipfile
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("prepare", "run", "timing", "check"))
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    package = root / "runtime"
    spec = json.loads((root / "release.json").read_text())
    if args.action == "prepare":
        wheel = root / spec["wheel"]
        if digest(wheel) != spec["sha256"]:
            raise ValueError("unexpected wheel")
        package.mkdir(exist_ok=False)
        with zipfile.ZipFile(wheel) as bundle:
            bundle.extractall(package)
    study = Path(__file__).resolve().parent
    sys.path[:0] = [str(package), str(study)]
    from mero_bp import _core

    if (
        not Path(_core.__file__).is_relative_to(package)
        or digest(Path(_core.__file__)) != spec["core"]
    ):
        raise RuntimeError("wrong native binary")
    if args.action == "prepare":
        import scipy

        info = {
            "python": sys.version,
            "cpu": platform.machine(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "release": spec,
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "thread_limits": {
                k: os.environ.get(k)
                for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            },
        }
        versions = sorted(
            (dist.metadata.get("Name", ""), dist.version)
            for dist in importlib.metadata.distributions()
        )
        info["environment_sha256"] = hashlib.sha256(json.dumps(versions).encode()).hexdigest()
        (root / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
        print(json.dumps(info), flush=True)
    elif args.action == "check":
        with (
            np.load(root / "pilot.npz", allow_pickle=False) as a,
            np.load(root / "reference.npz", allow_pickle=False) as b,
        ):
            meta = json.loads(a["meta"].item())
            if meta["mismatches"] or not meta["smoke"] or meta["source"] != spec["revision"]:
                raise ValueError("pilot did not pass")
            names = [arm["name"] for arm in meta["arms"]]
            if names != b["arms"].tolist() or not np.array_equal(a["rows"], b["rows"]):
                raise ValueError("local/compute ablation discrepancy")
            peak = meta["worker_rss_kib"] * 1024
            # Reserve 8 GiB for the parent, archive and compression. Keep 20% headroom.
            if (96 * peak + (8 << 30)) > 0.8 * (64 << 30):
                raise MemoryError("worker RSS exceeds declared production budget")
            check = {
                "worker_rss_kib": meta["worker_rss_kib"],
                "verified": meta["verified"],
                "independent_audit_mismatches": 0,
                "local_compute_disagreements": 0,
                "source": spec["revision"],
                "pilot_sha256": digest(root / "pilot.npz"),
            }
            with (root / "admitted.json").open("x") as f:
                json.dump(check, f, indent=2)
            print(json.dumps(check), flush=True)
    else:
        if "--smoke" not in args.options:
            if json.loads((root / "admitted.json").read_text())["source"] != spec["revision"]:
                raise RuntimeError("production requires a pilot of this release")
            if digest(study / "frozen.json") != spec["frozen"]:
                raise RuntimeError("frozen policy changed")
        program = study / f"{args.action}.py"
        sys.argv = [str(program), *args.options, "--revision", spec["revision"]]
        runpy.run_path(str(program), run_name="__main__")


if __name__ == "__main__":
    main()
