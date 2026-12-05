# Extended Gong BB campaigns

The direct Apptainer pilot uses the `campaign_*_stock_pilot.v4.yaml` and
`runtime.package-first.*.apptainer.local.yaml` pairs. The new campaign copies
use the simulator's current public BeamSearch adapter and preserve its
explicit search settings. Their locks and result paths are separate from
the older `campaign_*_upstream*.v4.yaml` configurations, which reproduce
the retired BeamSearch adapter under their original simulator revision.

The upstream campaigns pair five installed engines on each exact Gong matrix. Every case at a physical point has the same underlying full DEM, global shot IDs and observable truth. Each view has its own model hash and original-prior costs.

| Campaign | Setting | Budget |
| --- | --- | --- |
| [BB72 fixed pilot](campaign_bb72_stock_pilot.v4.yaml) | Z memory, 6 rounds, p = 0.003, Z-only | 64 shots, 320 decoder rows |
| [BB144 fixed view pilot](campaign_bb144_stock_pilot.v4.yaml) | Z memory, 12 rounds, p = 0.003, full and Z-only | 16 shared shots, 160 decoder rows |
| [BB144 research template](campaign_bb144_stock.v4.yaml) | Z memory, 12 rounds, p = 0.002, 0.003, 0.004, both views | 30 cases across three points, adaptive stopping |

The two fixed pilots keep the accepted numerical settings. MERO uses at most 90 iterations. Relay and PriorTilt each get 30 initial sweeps and at most ten six-sweep rounds. BeamSearch gets 30 initial sweeps, six per round, width four and at most ten rounds. Tesseract uses detector beam five and queue limit 50,000. PriorTilt's uniform phase is `[0.1, 0.5, 0.8, 2.0]`. The third value is the positive magnitude of the negative offset. The research template retains its independent scientific budgets and RNG streams. Use the fixed pilots to check a new installation. [Package installation and PBS launch](CLUSTER_START.md)

The earlier instrumented campaign files contain `_extended` in their names and use `beamsearch_matrix` and `tesseract_matrix`. Their archived package versions, runbook and existing data remain available. [Historical archive](CLUSTER_START_ARCHIVE.md), [Historical pilot results](PILOT_RESULTS.md)

## Run the local BB72 pilot

Activate the installed environment. Use absolute paths for the campaign and the prepared directory.

```sh
MERO=/absolute/path/to/mero-bp
EXT="$MERO/benchmarks/platform/extended"
PREPARED=/absolute/path/to/prepared-bb72
DATASET="$MERO/runs/apptainer-package-first-bb72-pilot"
RUNTIME="$EXT/runtime.package-first.bb72.apptainer.local.yaml"

qec-benchmark prepare "$EXT/campaign_bb72_stock_pilot.v4.yaml" \
  --output "$PREPARED/benchmark.lock.json"
qec-benchmark preflight --lock "$PREPARED/benchmark.lock.json" --runtime "$RUNTIME"
qec-benchmark run --lock "$PREPARED/benchmark.lock.json" --runtime "$RUNTIME"
qec-benchmark verify "$DATASET"
python -I "$EXT/analyze.py" "$DATASET" --lock "$PREPARED/benchmark.lock.json" \
  --expected-shots 64 --output "$PREPARED/report-64"
```

The local profiles request two CPUs including the coordinator and a 4GiB planning budget. To run the 16-shot BB144 pilot, select its YAML and `runtime.package-first.bb144.apptainer.local.yaml`. Use a separate prepared directory and `$MERO/runs/apptainer-package-first-bb144-pilot` as the dataset. Report with `--expected-shots 16`. [Historical upstream pilot results](PILOT_RESULTS_UPSTREAM.md)

## Choose sources and decoders in YAML

The provided campaigns use a catalog recipe. This source section selects six-round Gong BB72 at p = 0.003. The decoder's views select which detectors each engine receives. The raw matrix preprocessing merges only identical detector and observable supports.

```yaml
sources:
- id: bb
  kind: catalog
  recipe: bb/bravyi/gong-uniform-all-detectors
  parameters:
    code_instance: bb72
    rounds: 6
    memory_basis: Z
    p: 0.003
decoders:
- id: tesseract
  adapter: tesseract_upstream_matrix
  sources: [bb]
  views: [z_only]
  preprocessing:
    input_dem: raw
    merge_policy: detector_and_observable
    observable_conflicts: error
```

To use the simulator's built-in variant, replace the source section and keep the same source ID. Built-in and catalog recipes carry their own source identities.

```yaml
sources:
- id: bb
  kind: builtin
  provider: builtin.gong_bb_memory
  provider_version: 1
  parameters:
    code: bb72
    rounds: 6
    memory_basis: Z
    noise_profile: gong.ibm_circuit_noise.v1
    hzh: false
    p: 0.003
```

For source-qualified preparation without network, export the chosen catalog input on a connected environment with the catalog installed.

```sh
qec-catalog fetch bb/bravyi/gong-uniform-all-detectors \
  --params '{"code_instance":"bb72","rounds":6,"memory_basis":"Z","p":0.003}' \
  --output "$PROJECT/inputs/bb72"
```

Transfer the entire export directory. The YAML below assumes the campaign sits in the project root. Use `--offline` for the resulting preparation. A catalog recipe can also prepare offline from an already populated shared catalog cache. Set `QEC_BENCHMARK_CATALOG_CACHE` to that cache in the preparation environment or export it from the PBS site profile.

```yaml
sources:
- id: bb
  kind: portable_bundle
  lock: inputs/bb72/lock.json
```

Add, remove or change adapter cases in the YAML for a new prepared lock. Use `xyz` for the full detector view and `z_only` for the projected view. The upstream BeamSearch ID is `beamsearch_upstream_matrix`.

## Continue from 64 to 128 and compare

Once the initial coordinator exits, retain a copy of its complete dataset at `$ACCEPTED_64_SNAPSHOT`. Set `FRESH_RUNTIME` to a second runtime YAML that writes to a separate durable path at `FRESH_DATASET`. CPUs and buffering can differ between the runs. Continue the original dataset using the same lock.

```sh
LOCK="$PREPARED/benchmark.lock.json"
cp -a "$DATASET" "$ACCEPTED_64_SNAPSHOT"
qec-benchmark run --lock "$LOCK" --runtime "$RUNTIME" --max-shots 128
qec-benchmark run --lock "$LOCK" --runtime "$FRESH_RUNTIME" --max-shots 128

python -I "$EXT/analyze.py" "$DATASET" --lock "$LOCK" --expected-shots 128 \
  --compare "$FRESH_DATASET" --prefix "$ACCEPTED_64_SNAPSHOT" \
  --output "$PREPARED/report-128"
```

The report compares all scientific per-shot fields by sample, decoder case and global shot ID. Expected matches are 640 full rows and 320 retained prefix rows. For PBS, prepare the 128-shot attempt against the same campaign and work directory with `--attempt 2 --max-shots 128`, then use submit and verify with `--attempt 2`. Prepare the fresh comparator with a separate work and dataset path.

## Read the scientific report

The analyzer verifies stored checksums through the installed public reader and recounts logical mismatch, syndrome inconsistency, their per-shot union, and native nonconvergence where declared. Exact 95% Clopper–Pearson bounds and the BB per-round transform accompany the fixed pilot endpoint counts. Report paths are outside the durable datasets. Use the lock for the desired case roster. A store can retain case versions from other prepared locks after an update. The report retains their IDs with the point-wide resource totals so the selected-case counts remain interpretable.

The official Tesseract extension runs in a persistent isolated subprocess. Its per-shot low-confidence flag is separate from syndrome consistency. BeamSearch uses a sidecar with a fresh native instance per nonzero syndrome and reports syndrome consistency. Each report records the execution policy, dependency fingerprints and transport receipt where applicable. Unavailable upstream roles and work counters are `null` in JSON. Where work counters are present, keep their declared units. Compare original-prior correction costs within a single view and common matrix model. The fixed pilots record integration behavior under the supplied parameters.
