# MERO-BP

MERO-BP is a sparse message-memory min-sum decoder with a C++17 core and Python single-shot and batch interfaces. The selected defaults, exact arithmetic order and offset schedule are documented alongside the implementation. The offset construction follows Min Ye and Nicolas Delfosse's *PriorTilt*. [Algorithm](docs/algorithm.md) · [Numerics](docs/numerics.md) · [Defaults](configs/mero_default.json) · [PriorTilt](https://arxiv.org/abs/2611.13373)

## Install and use

Build a wheel with Python 3.12, a C++17 compiler, CMake, Ninja, scikit-build-core and pybind11. The tested versions and simulator pin are recorded in the development lock and environment notes. [Environment](docs/environment.md) · [Dependency lock](requirements/development.lock)

```bash
python -m pip install -r requirements/development.lock
CMAKE_BUILD_PARALLEL_LEVEL=4 python -m build --wheel --no-isolation
python -m pip install dist/mero_bp-*.whl
```

```python
import numpy as np
from mero_bp import MeroBPDecoder

decoder = MeroBPDecoder(
    check_matrix=np.array([[1, 1]], dtype=np.uint8),
    observable_flip_matrix=np.array([[0, 1]], dtype=np.uint8),
    prior=np.array([0.1, 0.2]),
    get_detail=True,
)
result = decoder.decode(np.array([1], dtype=np.uint8), shot_id=7)
assert result.converged and result.iterations == 1
assert result.estimated_observables.tolist() == [True]
```

Results include the observable prediction, original-prior correction weight, completed iteration count, convergence, and optional final marginals. The constructor accepts dense NumPy matrices and SciPy CSR/CSC matrices. Each decoder uses one thread and one reusable workspace. Packed calls, fixed shot IDs, exact native owned-memory accounting and bounded detailed batches are documented in the public contract. [Python API](docs/python_api.md)

## Verification

```bash
cmake --preset release
cmake --build --preset release --parallel 4
ctest --preset release
python -m pytest -q tests/python tests/setup
```

The standalone suite includes the six tiny and five historical golden replays and an instrumented allocation check. Use the `dev` and `asan` presets for debug and sanitizer checks. The core wheel requires NumPy and SciPy. Native simulator and plotting dependencies are optional.

## Shared-platform campaigns

The schema-4 campaigns run through the installed `qec-benchmark` CLI. The
simulator-owned `mero_bp_matrix` adapter consumes the shared prepared matrices
and explicit global shot IDs. The campaign workspace provides bounded pilots,
fixed-shot surface, color, and BB comparisons, and independent count and figure
generation. [Platform campaigns](benchmarks/platform/README.md)

## Historical native smoke and replot

The external factory loads into the pinned `qec-decoder-sim` main revision `ab548e71034f02f7458d0dd035e20768a6c8b319`. It uses native circuit preparation, sampling, task scheduling and durable per-shot Parquet. [Integration and setup](docs/modules/integration.md)

```bash
python -m pip install -r requirements/integration.txt
python -m pytest -q tests/integration
python scripts/run_native.py configs/smoke_surface_minimal.yaml --pilot
python scripts/run_native.py configs/smoke_bb72_minimal.yaml --pilot
python scripts/run_native.py configs/smoke_surface.yaml --pilot
python scripts/run_native.py configs/smoke_bb72.yaml --pilot
SOURCE_DATE_EPOCH=1796336265 FORCE_SOURCE_DATE=1 \
  python python/mero_bp/benchmark/analyze.py runs/surface_figure_smoke runs/bb72_figure_smoke
SOURCE_DATE_EPOCH=1796336265 FORCE_SOURCE_DATE=1 python python/mero_bp/benchmark/analyze.py --plot-only
```

The figure uses separate surface parity and BB72 block-survival metrics, both per round with exact 95% confidence intervals. Plotting requires rsmf, TeX Live with RevTeX 4.2 and `pdftocairo`. [Vector PDF](artifacts/figures/mero_smoke.pdf) · [PNG](artifacts/figures/mero_smoke.png) · [Counts and run identities](artifacts/summary/mero_smoke.json)

## Historical cluster deployment

Build an offline wheelhouse from the MERO revision and the pinned simulator Git object. Install it on a compatible Python ABI, OS and CPU baseline using pip with `--no-index --find-links`.

```bash
python scripts/build_wheelhouse.py --simulator-checkout ../qec-decoder-sim \
    --output build/mero-wheelhouse --jobs 4
python -m pip install --no-index --find-links build/mero-wheelhouse \
    mero-bp 'qec-decoder-sim[benchmark]'
```

Production runs use one point, view and decoder case per run directory. The launcher checks a matching measured resource profile and deployment receipt before native preflight. Worker/task/queue/writer capacity, scratch, and replica size must fit the job's CPU, memory and storage allocation. Use unique global replica indices for independent seed manifests. The cluster templates are starting points for deployment-host measurement. [Cluster execution](docs/cluster_execution.md) · [Resource accounting](docs/memory_budget.md) · [Measured checks](docs/phase_results/phase_06.md)

[Project status](STATUS.md) · [Decisions](docs/decisions.md) · [Phase evidence](docs/phase_results/) · [Source attribution](docs/THIRD_PARTY.md)
