# Extended Gong BB campaigns

These schema-4 campaigns use the installed simulator registry. All five adapters receive the same prepared matrix within each detector view, with the same physical samples and logical observable order across views.

| Campaign | Setting | Fixed budget and expected rows |
| --- | --- | ---: |
| `campaign_bb72_extended_pilot.v4.yaml` | Catalog Gong BB72, Z memory, six rounds, p = 0.003, Z-only | 64 physical shots, 320 decoder rows |
| `campaign_bb144_extended_pilot.v4.yaml` | Catalog Gong BB144, Z memory, 12 rounds, p = 0.003, full and Z-only | 16 shared physical shots, 160 decoder rows |
| `campaign_bb144_extended.v4.yaml` | Catalog Gong BB144, Z memory, 12 rounds, p in 0.002, 0.003, 0.004, both views | Adaptive research template with 30 cases across three points |

The two pilots cap MERO at 90 iterations. Relay and PriorTilt each use 30 initial sweeps plus at most ten six-sweep rounds. BeamSearch uses 30 initial sweeps, six sweeps per branch round, width four and at most ten rounds. Tesseract uses detector beam five and queue limit 50,000. PriorTilt's uniform phase is `[0.1, 0.5, 0.8, 2.0]`. Its third value is the positive magnitude of the negative offset. The production template retains its independent native budgets, explicit RNG streams and shared-matrix comparison. Use the tiny pilots to verify execution and durable continuation.

Activate the pinned platform environment before running the installed CLI. Use the cluster setup for release, site profile and PBS commands. [Cluster start](CLUSTER_START.md)

## Run the local BB72 pilot

```bash
MERO=/absolute/path/to/mero-bp
EXT="$MERO/benchmarks/platform/extended"
PREPARED=/absolute/path/to/prepared-bb72
DATASET="$MERO/runs/extended-bb72-pilot"

qec-benchmark prepare "$EXT/campaign_bb72_extended_pilot.v4.yaml" \
  --offline --output "$PREPARED/benchmark.lock.json"
qec-benchmark preflight --lock "$PREPARED/benchmark.lock.json" \
  --runtime "$EXT/runtime.pilot.local.yaml"
qec-benchmark run --lock "$PREPARED/benchmark.lock.json" \
  --runtime "$EXT/runtime.pilot.local.yaml"
qec-benchmark verify "$DATASET"
python -I "$EXT/analyze.py" "$DATASET" --lock "$PREPARED/benchmark.lock.json" \
  --expected-shots 64 --output "$PREPARED/report-64"
```

The local runtime requests two CPUs including the coordinator and a 2 GiB memory cap. Its durable path is relative to the runtime file. For the 16-shot BB144 view check, prepare its YAML to a separate lock directory and select a runtime with a separate durable dataset path. Run the analysis with the BB144 lock and `--expected-shots 16`.

## Continue from 64 to 128 and compare

Capture the accepted 64-shot dataset snapshot after its coordinator exits. Continue the same dataset and same lock with the 128-shot completion override. A second runtime with a separate durable path supplies the independent 128-shot run. The analysis checks all scientific fields in the completed run and in the retained prefix.

```bash
LOCK="$PREPARED/benchmark.lock.json"
qec-benchmark run --lock "$LOCK" --runtime "$EXT/runtime.pilot.local.yaml" --max-shots 128
qec-benchmark run --lock "$LOCK" --runtime "$FRESH_RUNTIME" --max-shots 128

python -I "$EXT/analyze.py" "$DATASET" --lock "$LOCK" --expected-shots 128 \
  --compare "$FRESH_DATASET" --prefix "$ACCEPTED_64_SNAPSHOT" \
  --output "$PREPARED/report-128"
```

Set `FRESH_RUNTIME` to the second runtime file, `FRESH_DATASET` to its durable path, and `ACCEPTED_64_SNAPSHOT` to the retained dataset snapshot. The expected comparison counts are 640 full decoder rows and 320 original prefix rows. Use a new runtime file for operational changes such as the CPU allocation and retain the same prepared lock.

## Understand the reports

The analysis verifies stored checksums through the installed public reader and independently recounts committed records. It checks the full shot ranges and paired truth, authenticates common matrix and cost identities, and preserves separate counts for logical mismatch, syndrome inconsistency, their union, and reported native nonconvergence. The BB display uses block error per round with two-sided exact 95% endpoint intervals for the fixed pilots. The JSON retains observable-level failures, declared native work units and separate categorical diagnostics such as search termination and low confidence. An unavailable role is `null` in JSON and blank in CSV.

Compare original-prior correction costs within a view and a common matrix hash. Work counts retain the native units for sequential BP, branch sweeps, search branches and modified rounds. Runtime snapshots and execution receipts provide measured resource and throughput scope. These short shared-graph pilots exercise numerical and storage interoperability.

The installed release verification records the fixed-run counts, continuation, and PBS rehearsal. [Pilot results](PILOT_RESULTS.md)
