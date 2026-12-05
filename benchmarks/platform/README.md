# Shared-platform MERO campaigns

These campaigns use the simulator's installed schema-4 CLI and the `mero_bp_matrix` adapter. MERO and Relay-BP consume the same prepared matrix model in each detector view. They share samples from the full physical DEM with PyMatching on surface circuits and stock Chromobius on color circuits. The exact noise, round, and prior conventions are recorded in the campaign YAML and the prepared lock.

Install the simulator, the separate MERO native wheel, and the other decoder wheels from the reviewed platform bundle. The catalog pilot also uses the catalog wheel.

## Local pilot

Commands work from any directory with the installed CLI and the absolute campaign path.

```bash
MEROSRC=/absolute/path/to/mero-bp
CAMPAIGNS="$MEROSRC/benchmarks/platform"
PREPARED=/absolute/path/to/prepared
qec-benchmark prepare "$CAMPAIGNS/campaign_surface_pilot.v4.yaml" \
  --output "$PREPARED/surface-pilot/benchmark.lock.json"
qec-benchmark preflight --lock "$PREPARED/surface-pilot/benchmark.lock.json" \
  --runtime "$CAMPAIGNS/runtime.surface-pilot.local.yaml"
qec-benchmark run --lock "$PREPARED/surface-pilot/benchmark.lock.json" \
  --runtime "$CAMPAIGNS/runtime.surface-pilot.local.yaml"
qec-benchmark verify "$MEROSRC/runs/platform-surface-pilot"
```

The surface pilot runs 256 shots across all six cases at distance 5 and p = 0.001. Prepare `campaign_catalog_pilot.v4.yaml` and use `runtime.catalog-pilot.local.yaml` for the 256-shot catalog Gong BB72 pilot. Both profiles resolve their durable paths relative to the profile file.

The optional host Python or Conda PBS pilot uses the same prepared lock and `runtime.surface-pilot.pbs.yaml`. Render the job with `qec-benchmark submit --lock ... --runtime ... --dry-run`. Set allocation and environment fields in the site profile for the approved cluster. The portable bundle contains the reviewed site profile, shard inventory, and installation receipts. A second `run` against the same lock and durable dataset verifies the committed prefix and resumes the selected point.

For ordinary PBS submission through Apptainer, use the [BB72 and BB144 package-first pilots](extended/CLUSTER_START.md). The `runtime.*.local.yaml` profiles in this directory are for local development. Choose explicit CPU and memory limits matched to the PBS allocation when adapting one for a new host-submitted job.

## Legacy one-point YAMLs on PBS

The existing BB72 schema-2 and surface schema-1 templates specify eight CPUs
and 8GiB in their native execution fields. For an editable copy or a config
produced by `scripts/make_cluster_configs.py`, submit from the repository root.

```sh
qsub -v CONFIG_FILE=configs/cluster_bb72.yaml scripts/preflight_cluster_legacy.pbs.sh
qsub -v CONFIG_FILE=configs/cluster_surface.yaml scripts/preflight_cluster_legacy.pbs.sh
```

The preflight script requests eight CPUs and 8gb and uses the benchmark module
from the shared container. Keep replica seeds and durable directories distinct.
Legacy production still uses `scripts/run_native.py` with the exact historical
simulator package, the accepted measured resource profile and its deployment
receipt. The native driver verifies those identities and sets
`MERO_MAX_WORKSPACE_BYTES` from the admitted profile.
[Native driver admission and receipts](../../docs/modules/integration.md)

## Fixed-budget smoke

Prepare each full campaign into its own portable directory and run it with the matching local profile or equivalent PBS site profile.

| Family | Campaign | Local profile | Physical points | Cases per point |
| --- | --- | --- | ---: | ---: |
| Rotated surface Z | `campaign_surface.v4.yaml` | `runtime.surface.local.yaml` | 12 | 6 |
| Superdense color Z | `campaign_color.v4.yaml` | `runtime.color.local.yaml` | 16 | 5 |
| Gong BB Z | `campaign_bb.v4.yaml` | `runtime.bb.local.yaml` | 8 | 4 |

Each point commits 10,000 physical shots and uses the configured native defaults. The complete grids contain 360,000 physical shots and 1,840,000 decoder rows. Select an individual point with the full shard ID in the prepared plan.

## Recount and plot

```bash
python "$CAMPAIGNS/report.py" "$MEROSRC/runs/platform-surface" \
  --family surface --lock "$PREPARED/surface/benchmark.lock.json" \
  --output /absolute/path/to/surface-report --full-grid
python "$CAMPAIGNS/report.py" --plot-only --output /absolute/path/to/surface-report
```

Use `--family color` or `--family bb` with the corresponding dataset and lock. Omit `--full-grid` for complete 10,000-shot representative points. Use `--counts-only --expected-shots 256` for the bounded pilots and `--family catalog` for the catalog pilot.

The report verifies stored artifacts and independently recounts bounded batches using their global shot IDs. It checks paired truth, matrix hashes, exact intervals, and declared metadata roles. It writes integer counts and observable-level denominators, iteration and convergence summaries, provenance, observed resources, and the resolved plan records. The rsmf figure requires RevTeX 4.2 and `pdftocairo` to render and rasterize the exact PDF. Figures remain `AWAITING_USER_REVIEW` until accepted. The pinned legacy launch and analysis paths are described in the [main README](../../README.md).
