# Development environment

Phase 0 used the provided `qec-decoder-sim` Conda environment on Linux x86_64. CPython 3.12.16, GCC 11.4.0, CMake 4.5.1, Ninja 1.13.2, scikit-build-core 1.1.2 and pybind11 3.1.0 were selected for builds. The release core uses C++17, Release optimization, `-fno-fast-math` and `-ffp-contract=off`. CMake enables interprocedural optimization when its compiler check passes. The sanitizer preset uses ASan and UBSan. No host-specific CPU extensions are required by the wheel.

The exact development distributions are frozen in [development.lock](../requirements/development.lock). The simulator is pinned separately by [integration.txt](../requirements/integration.txt) and [upstream_lock.json](../configs/upstream_lock.json). The installed simulator wheel's 202 shipped package files matched the adjacent clean checkout at the lock's commit. TeX Live has RevTeX and Poppler 22.02.0 rasterized the rsmf 0.2.1 prerequisite plot. See [upstream verification](source_audit/implementation_contract_check.md).

The host exposed 20 logical CPUs and approximately 7.7 GiB total system memory. The work uses at most eight cores as authorized. With no recognized job allocation, the native resource discovery returned its conservative 2 GiB fallback. The workspace and /tmp are ext4 and /dev/shm is tmpfs. Admission for production depends on measurements from the actual deployment allocation.

```bash
conda activate qec-decoder-sim
python -m pip install -r requirements/development.lock -r requirements/integration.txt
python scripts/validate_setup.py --with-simulator
cmake --preset dev
cmake --build --preset dev --parallel 8
ctest --preset dev
```

Run the same three CMake commands with `release` and `asan` for the other standalone gates. Install a built wheel outside the checkout for public API and native verification.
