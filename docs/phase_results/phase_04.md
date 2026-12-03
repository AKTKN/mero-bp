# Phase 4 — Installed Python API and request bounds

- Built a CPython 3.12 linux_x86_64 wheel with `CMAKE_BUILD_PARALLEL_LEVEL=4 python -m build --wheel --no-isolation --outdir build/scalar-wheel`. Scalar wheel SHA-256 `40fe872187c8aabbfcb6a6d7fd2fe494569baa2079240bcdb480fa10354bc278`.
- `python -m pytest -q tests/python/test_decoder.py` passed 19 tests in 20.44 s on the installed wheel. Coverage includes exact historical and tiny results, constructor normalization, CSR/CSC/dense equivalence, copy isolation, read-only ownership, packed and empty rows, uint64 validation, default identity vectors and spawn, read-only parameter snapshots, same-instance busy errors, independent instances, memmap chunking, byte and native workspace admission, and overflow recovery.
- `python -m pytest -q tests/setup/test_cluster_tools.py` passed 12 tests and 13 subtests.
- Created `build/core-only` with `python -m venv` and installed the scalar wheel using `pip install --no-index --find-links build/wheelhouse`. From /tmp with that environment, executed the public one-check example, checked the working-memory ledger, and verified that Stim, qec-decoder-sim, matplotlib and rsmf were absent.
- Independent binding compilation and tests verified aligned arrays, GIL release, owning outputs and unaligned or incorrect dtype rejection. Moving the single-shot layout into the binding removed the NumPy 2.5 deprecation in shape assignment.

Phase 3 commit: `2e6e7c9`. Push is blocked by the absence of a MERO-BP remote.
