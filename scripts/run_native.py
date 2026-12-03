#!/usr/bin/env python3
"""Set native library thread ceilings before importing the benchmark runner."""

import os


def main() -> int:
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[name] = "1"
    from mero_bp.benchmark.run import main as run_main

    return run_main()


if __name__ == "__main__":
    raise SystemExit(main())
