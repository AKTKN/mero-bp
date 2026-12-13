# Physical inputs for the serial and layered study

[models.py](../../benchmarks/serial_layered_study/models.py) prepares a matched
single-basis detector error model (DEM) and exactly one sample split. Circuit
creation is local. Replay needs NumPy and SciPy. A decoder receives only its
matrix, original probabilities, syndrome and shot key. The sampled error vector
and sampled logical word belong to evaluation.

## Circuit choices

| Code | Rounds | Basis | H rows × columns | H edges | O rows | Source |
|---|---:|---|---:|---:|---:|---|
| BB72 | 6 | X | 252 × 2232 | 7776 | 12 | Gong IBM uniform circuit |
| GB102 | 9 | X | 510 × 6528 | 32538 | 22 | Uniform-rate adaptation of the PriorTilt source |
| BB144 | 12 | X and Z | 936 × 8784 | 30672 | 12 | Original PriorTilt uniform circuits |

The [PriorTilt catalog audit](../../benchmarks/platform/priortilt_paper/catalog/matrix_audit.json)
pins author revision `8eefd37d694b5942fe60ec6d5c82ce97f3d2a450`. The loader
verifies source SHA-256 before parsing a file. Follow the
[offline author input guide](../../benchmarks/platform/priortilt_paper/catalog/README.md)
to prepare the portable bundles under `QEC_PAPER_PORTABLE_ROOT`. The local
validation copy is also recognized. Keep the original IonQ CC BY-NC-SA 4.0
files and derived sample archives in restricted storage.

* BB144 uses the exact X or Z source at each rate. The raw DEM must match the
  published audit byte for byte. The preparation audit also compared the
  canonical check CSR, observable CSR and float64 prior digests against all
  three X-memory records. The nine comparisons agreed.
* GB102 uses the author's X-memory gate order and noisy locations from
  `p=0.002`. Its original heterogeneous moving-qubit rates do not cover the
  requested uniform grid. The study sets every existing one- and two-qubit
  depolarization and measurement-flip probability to the requested p, including
  at 0.002. This changes reset, movement and readout noise. These results
  therefore describe a derived uniform-noise circuit. Gate schedules and the
  number of noisy locations still vary across code families.
* BB72 uses the simulator's Gong IBM builder, with the same ordered polynomials
  and `hzh=False` as the extended campaign. Both sectors are measured. Only
  the selected memory detectors are kept before strict extraction, retaining
  every physical gate, noise instruction and logical observable. This defines
  error bits on the projected single-sector DEM.

For every code, the simulator's `strict_dem` and `dem_matrices` preserve
undecomposed error columns, including any detectorless logical mechanisms.
The prior for a column is its DEM probability. Detector rounds run from 0
through the final data boundary. The author files omit coordinates. The latest
record referenced by a detector gives its round, with n measurements per
extraction cycle and n final data readouts. Exactly n/2 detectors must appear
at every time. For Gong the result must also equal the explicit time coordinate.

### Why the BB144 order matters

Within a round, Gong check number i corresponds to author detector
`12 * (i % 6) + i // 6`. Using this permutation for schedule construction
retains the author's syndrome, error and logical domains. For X and Z at
p = 0.004 the reordered matrix and the respective Gong circuit share all
8784 column supports and agree exactly in H Hᵀ. Natural author order gives
24 mixed and 148 time-block layers for both bases. Gong order gives 20 and
172 in X, and 18 and 172 in Z. This is a schedule choice with a measurable
effect on coloring.

The archived X regression fixture has the same support pattern under this
permutation. Its probabilities and observable basis are unsuitable for
substituting into these samples. At p = 0.003, 1152 of the 8784 matched
column priors differ from the author X model at relative tolerance 1e-11.

## Reproduction

Use the pinned simulator environment from the root deployment. The observed
versions were Python 3.12.16, Stim 1.16.0, qec-decoder-sim 0.1.0, NumPy
2.5.5 and SciPy 1.18.1. Prepare Dev in a fresh directory.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p build/serial-inputs
python benchmarks/serial_layered_study/models.py build/serial-inputs/dev --split dev \
  > build/serial-inputs/dev-manifest.jsonl
python -I -m pytest -q tests/python/test_study_models.py
```

After freezing design choices and thresholds, prepare Test separately.

```bash
python benchmarks/serial_layered_study/models.py build/serial-inputs/test --split test \
  > build/serial-inputs/test-manifest.jsonl
```

The default grid has BB72 X at 0.002, 0.003 and 0.004, GB102 X at 0.001,
0.002 and 0.003, and BB144 X/Z at 0.004. Test adds BB144 X at 0.003 and
0.002. Dev has 4096 shots per point. Test has 32768 per point, except for
65536 and 131072 at the two lower BB144 X rates. To prepare only one point,
add e.g. `--code bb144 --basis X --p 0.004`.

### Sampling and integrity

The simulator's `SamplingIdentity` uses the exact raw DEM SHA-256 as its
model key, the installed Stim version, a block size of 256 and seed scheme
1. Root seeds are 2026121301 for Dev and 2026121302 for Test.
`block_seed` fixes the Stim call for each absolute block. Each call requests
the actual mechanism bits along with detector and logical bits, so the three
arrays are paired. Preparation checks both sparse products against Stim for
every shot. These checks are separate from assessing decoder outputs.

The archive stores one compressed byte stream with offsets for direct access
to each block. The caller loads a point once with `load_model(path)`, then
calls `sample_block(model, split, block)` for a zero-based block. The three
returned contiguous uint8 matrices have shape (256, M), (256, K) and
(256, N) for detectors, logical bits and mechanism truth. Only the requested
block is decompressed. The loader checks model and sample hashes and rejects
the wrong split and out-of-range blocks. Archive replay avoids platform
differences in Stim random streams. When regenerating on different hardware,
compare the stored sample hashes before pooling results.
