# PriorTilt paper circuit inputs

The external catalog snapshot uses the fixed-artifact loader in `qec-benchmark-catalog` 0.0.1 at `06f02b22915da8e59ae7ab961a602fe740096f6f`. It covers the 26 single-basis circuits from the author's manifest at `8eefd37d694b5942fe60ec6d5c82ce97f3d2a450`. `p` is the CNOT error-rate parameter in the published circuits. The raw files and author source are copyright IonQ and licensed CC BY-NC-SA 4.0. Keep their bytes in ignored local storage or restricted shared storage. [Paper](https://arxiv.org/abs/2611.13373v1) · [Author implementation](https://github.com/ionq-publications/PriorTiltDecoder/tree/8eefd37d694b5942fe60ec6d5c82ce97f3d2a450) · [Manifest](https://github.com/ionq-publications/PriorTiltDecoder/blob/8eefd37d694b5942fe60ec6d5c82ce97f3d2a450/StimCircuit/manifest.json) · [Author license](https://github.com/ionq-publications/PriorTiltDecoder/blob/8eefd37d694b5942fe60ec6d5c82ce97f3d2a450/LICENSE)

The installed bundled snapshot had 93 recipes and 130 fixed artifacts. BB144 at p=0.001 in both bases matched the original-byte hashes in its `bb/bravyi/beamsearch-uniform` recipe. No bundled recipe names the PriorTilt source or covers the full grid. Using the PriorTilt-qualified recipe for both overlapping files preserves a single choice of source metadata for campaign identity.

| Recipe | Code | Cycles | X/Z pairs | Noise |
|---|---|---:|---:|---|
| `bb/priortilt-paper/bb144` | [[144,12,12]] | 12 | 5 | Bravyi et al. uniform circuit-level |
| `bb/priortilt-paper/bb70` | [[70,6,9]] | 9 | 4 | Tripier et al. moving-qubit, loss and leakage omitted |
| `gb/priortilt-paper/gb102` | [[102,22,9]] | 9 | 4 | Tripier et al. moving-qubit, loss and leakage omitted |

[Bravyi et al.](https://arxiv.org/abs/2308.07915) · [Tripier et al.](https://arxiv.org/abs/2604.19481)

## Acquire once on a permitted connected host

From the MERO repository root with its pinned benchmark environment active, acquire the author checkout and use the checked-in snapshot. A preexisting checkout containing the pinned revision can be used for the snapshot check. Staging also requires the pinned working-tree `priortilt/dem.py` for the conversion audit.

```bash
campaign="$PWD/benchmarks/platform/priortilt_paper"
inputs="$PWD/runs/priortilt_paper/inputs"
author="$inputs/PriorTiltDecoder"
mkdir -p "$inputs"
git clone https://github.com/ionq-publications/PriorTiltDecoder.git "$author"
git -C "$author" checkout --detach 8eefd37d694b5942fe60ec6d5c82ce97f3d2a450

qec-catalog --snapshot "$campaign/catalog/snapshot.json" validate
qec-catalog --snapshot "$campaign/catalog/snapshot.json" describe gb/priortilt-paper/gb102
qec-catalog --snapshot "$campaign/catalog/snapshot.json" available gb/priortilt-paper/gb102
python "$campaign/catalog/build_snapshot.py" --upstream-source "$author" --check
python "$campaign/catalog/stage.py" --upstream-source "$author" \
  --cache-dir "$inputs/catalog-cache" --output "$inputs/portable" \
  --report "$inputs/matrix_audit.json"
```

For an offline replay on an allowed preparation host, pass `--offline` to the staging command with the same cache. For PBS, stage the entire portable root on shared storage. The site setting `QEC_PAPER_PORTABLE_ROOT` points to that root. Keep `lock.json`, `metadata.json`, `circuit.stim` and `source.stim` together for every point. For example, BB144 p=0.003 X-memory is `bb144/p0p003/memory_x/lock.json` relative to the root. An alternative offline preparation uses the catalog recipe and the staged cache through `QEC_BENCHMARK_CATALOG_CACHE`.

```bash
qec-catalog --offline validate "$inputs/portable/bb144/p0p003/memory_x/lock.json" --strict-dem
python -m pytest -q "$campaign/catalog"
```

`build_snapshot.py` derives paths from the author manifest, verifies the pinned SHA-256, reads the immutable Git blobs and applies the catalog validator. `stage.py` prefetched through the catalog's public fixed-artifact API and exported through `CircuitBundle.export()`. The original bytes total 7,233,036 bytes. The audit records separate original source, canonical Stim, strict raw DEM and ordered sparse model digests. Catalog and portable preparation produced equal prepared-source IDs and equal complete sampling models for every point.

## Matrix evidence

The circuit audits checked data resets and terminal readout against the memory-basis label, counted cycle measurement groups and checked each CNOT's accompanying channel and target pairs against the published p. Counting the published complete extraction cycles gives 12 for BB144 and 9 for BB70 and GB102. The `xyz` view in schema 4 retains all delivered detectors in source order and every logical observable. The two dedicated jointly decoded BB144 XYZ inputs are outside the selected manifest grid.

The official conversion groups by detector support and keeps the last observable support. On Stim 1.16.0 all 26 standard raw DEMs had unique detector supports, zero observable conflicts and zero events with empty detector support. The raw and merged counts therefore agree here. Direct comparison using the pinned author conversion found bit-identical f64 priors and identical H and O entries in the original column order for every point. The tested code, shapes and counts are in the audit receipt. [Published conversion](https://github.com/ionq-publications/PriorTiltDecoder/blob/8eefd37d694b5942fe60ec6d5c82ce97f3d2a450/priortilt/dem.py) · [Matrix audit receipt](matrix_audit.json)

| Code | Audited circuits | H shape | O shape | Raw and merged mechanisms |
|---|---:|---:|---:|---:|
| BB144 | 10 | 936 × 8,784 | 12 × 8,784 | 8,784 |
| BB70 | 8 | 350 × 3,850 | 6 × 3,850 | 3,850 |
| GB102 | 8 | 510 × 6,528 | 22 × 6,528 | 6,528 |

The catalog validation, deterministic snapshot check and online staging exited successfully with all 26 locks. Offline staging of the same files reproduced the audit JSON byte for byte. A relocated BB144 p=0.003 X-memory lock loaded against an empty cache with identical source and sampler model IDs. The same relocated test rejected both a changed and a missing original `source.stim`. The seven catalog tests passed, including hand-derived boundary priors, retained logical-only and empty events, explicit conflict diagnostics and exact rejection of an altered prior. Full campaign and compute-node evidence is tracked in the benchmark handoff.
