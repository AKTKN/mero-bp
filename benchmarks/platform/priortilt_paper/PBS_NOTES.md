# PBS deployment

## Direct PBS job on the deployed cluster

From the MERO-BP repository root, `qsub cluster/run_simulation.sh` submits the
deployed BB144 `p=0.004` campaign. Its node pin and cluster log paths are kept
in the site script. PBS requests one node with 96 CPUs and 350gb; the deployed
`runtime.yaml` uses 96 CPUs, a 350GiB simulator budget, and the local scheduler
inside Apptainer. The job prepares a new lock in `work/<job-id>/` and retains
the existing BB144 dataset under `cluster/runs/priortilt/bb144`.

The script uses `$HOME/containers/qec-decoder/bin/qec-exec` by default. Prepare,
preflight, run, verify and analyze with the same container environment. The
deployed YAML uses MERO, PriorTilt and Relay-BP. Its original catalog
acquisition policy permits fetching on a cache miss. Once the exact cache is
staged and the site cache path is exported, submit with
`qsub -v OFFLINE=1 cluster/run_simulation.sh` to require offline preparation.
Add `PREFLIGHT_ONLY=1` to inspect the allocation plan without decoding.
Submit a full job only after the bounded checks and within the approved site
allocation. Keep each job's lock and use a new prepared directory after an
implementation changes. [Catalog staging and portable inputs](catalog/README.md)

## Optional automatic PBS workflow with host Python or Conda

The campaign uses the schema-4 launcher at simulator main revision
`ca3bab60a13f770c4afc274ccc0d0cd25d006d2f`. Run the commands below from the MERO-BP
root. `plan` and `--dry-run` print their requests without writing files or
contacting the scheduler. `setup`, `prepare` and `verify` submit their named
PBS stage jobs. `submit` sends the prepared two simulation jobs, one for each
physical memory basis. Each simulation job runs the four selected decoders.
[Simulator PBS documentation](https://github.com/AKTKN/qec-decoder-sim/blob/ca3bab60a13f770c4afc274ccc0d0cd25d006d2f/docs/development/package_first/PBS.md)

## Configure the site

```bash
paper=benchmarks/platform/priortilt_paper
site="$paper/runtime/site.env"
launch="$paper/scripts/campaign.sh"
cp "$paper/runtime/site.env.example" "$site"
```

Set the absolute shared paths in the profile. Use `QEC_PYTHON` for an existing
Python environment or `QEC_CONDA` and `QEC_CONDA_ENV` for Conda; the same choice
is used by preparation, simulation and verification. Copy
`runtime.override.example.json` to `runtime.override.json` and point
`QEC_PAPER_RUNTIME_OVERRIDE` to its absolute path for per-code operational
settings. The `default` block applies before a block keyed by code. Override
`execution`, `storage`, `logging` and PBS resource settings within `scheduler`.
Set result and work roots and interpreter selection in `site.env`. Keep the
catalog cache environment assignment exported for preparation jobs. The
planner needs Python 3.10+ and uses PyYAML for `--input portable`; set
`QEC_PAPER_PLANNER_PYTHON` in the login shell to select that interpreter.
Keep each prepared attempt's site profile at its original path for checksum
verification. To change site settings for a later attempt, copy the profile
and override to separate files, such as `site.resume.env` and
`runtime.override.resume.json`. Keep the run and work roots for continuation.

Keep one `QEC_PAPER_RUN_ROOT/<code>` for all rates of a code. Each code/rate
gets its own `QEC_PAPER_WORK_ROOT/<code>/<rate>` and prepared lock. For an
independent pilot use separate run and work roots in a separate profile. To
extend an accepted prefix, keep both roots and the selected input mode. Use
durable, POSIX shared storage for results, the lock, staged inputs and
receipts. Keep `storage.scratch: auto` to let the simulator use private PBS
`TMPDIR` staging when available. The simulator publishes committed segments
to the shared results directory. Clean temporary scratch after the job has
exited and the durable generation has been verified. Retain the work and
dataset directories for continuation.

## Install and stage on a permitted host

Build independent wheels on a compatible build or compute host. The reviewed
Linux x86-64 stack uses CPython 3.12.16 and glibc 2.35.
`runtime/requirements.offline.txt` pins the selected distributions including
the plotting stack. Use the simulator's constraints file for the transitive
versions and the pinned checkouts for packages whose version is shared across
revisions. Keep the IonQ license notices with the wheels and artifacts in
the permitted research environment.
[Package-first install guide](https://github.com/AKTKN/qec-decoder-sim/blob/ca3bab60a13f770c4afc274ccc0d0cd25d006d2f/docs/development/package_first/INSTALL.md)

```bash
# Set SIM, CATALOG, PYTHON and WHEELS to absolute paths on the build host.
git -C "$SIM" rev-parse HEAD
git -C "$CATALOG" rev-parse HEAD
constraints="$SIM/docs/development/package_first/constraints-py312-linux-x86_64.txt"
prior='git+https://github.com/ionq-publications/PriorTiltDecoder.git@8eefd37d694b5942fe60ec6d5c82ce97f3d2a450#subdirectory=decoder'
mkdir -p "$WHEELS"
CMAKE_BUILD_PARALLEL_LEVEL=1 "$PYTHON" -m pip wheel -c "$constraints" --wheel-dir "$WHEELS" \
  "$SIM[benchmark]" "$CATALOG" "$PWD"
CARGO_BUILD_JOBS=1 "$PYTHON" -m pip wheel -c "$constraints" --wheel-dir "$WHEELS" "$prior"
bash "$SIM/scripts/cluster/build_beamsearch_upstream.sh" "$PYTHON" "$WHEELS"
"$PYTHON" -m pip wheel -c "$constraints" --find-links "$WHEELS" --wheel-dir "$WHEELS" \
  -r "$paper/runtime/requirements.offline.txt"
(cd "$WHEELS" && sha256sum -- ./*.whl >wheel-sha256.txt)
```

Stage the wheelhouse and set `QEC_WHEEL_DIR`. With a new venv set
`QEC_BOOTSTRAP_PYTHON` to the compatible compute-node Python. After the setup
job completes, use the selected Python in a compute allocation to save the
doctor report and `pip check`. Keep the smoke and profiling environments fixed
while jobs use their locks.

```bash
bash "$launch" setup --site "$site" --dry-run
bash "$launch" setup --site "$site"
qstat -fx SETUP_JOB_ID

# Use the chosen environment in an allocated shell.
sh "$SIM/scripts/cluster/package_doctor.sh" "$PYTHON" \
  qec-decoder-sim qec-benchmark-catalog mero-bp priortilt-rs relay-bp beam-search-decoder \
  > package-doctor.json
"$PYTHON" -m pip check
```

The catalog staging command in the campaign README seals the exact source
payloads and portable records. Use `--offline` with the staged catalog cache,
or add `--input portable` to read the exported lock and payload for each basis.
The wrapper checks the portable snapshot and author revision, and the recipe,
source path, parameters, byte count and original digest against the campaign
manifest. The simulator and catalog verify the locked payload. Keep all
files of each portable bundle together. Match the recorded catalog environment
when comparing point identities across acquisition modes. Submission checks
the frozen lock's prepared source IDs against the reviewed inputs. If a source
ID differs with catalog preparation, review the catalog environment or prepare
from the verified portable inputs in a separate work directory.

## Prepare and run the first pilot

Preview one rate and the full roster. Bare plans show the default paths and
allocations, while `--site` supplies exact production paths and commands.
Launch actions default to at most two requests. For example a whole-code
BB144 preparation requests five jobs and requires `--max-jobs 5`.

```bash
bash "$launch" plan --code bb144 --p 0.003 --site "$site"
bash "$launch" plan --all --site "$site"
bash "$launch" prepare --code bb144 --p 0.003 --site "$site" --offline --max-shots 256
qstat -fx PREPARE_JOB_ID

# After preparation exits successfully, use the work root from site.env.
source "$site"
work="$QEC_PAPER_WORK_ROOT/bb144/p0p003"
sha256sum --check --strict "$work/jobs/attempt-1/ready.sha256"
bash "$launch" submit --code bb144 --p 0.003 --site "$site" --dry-run
bash "$launch" submit --code bb144 --p 0.003 --site "$site"
```

The native preparation stage preflights the lock's 1,000,000-shot policy.
Use `job-plan.json` and the rendered scripts to confirm the submitted cap
of 256. Set preparation resources to cover the simulation allocation when
checking its intended worker count because preflight also sees the preparation
job's actual limits. Review `preflight.json` for the resolved models,
installations, memory and task plan before simulation.

After both jobs exit, check their statements of completion and the per-point
execution receipts. At 256 shots per basis the two points should commit 2,048
decoder rows. Verification scans the entire code dataset and writes its report
to the scheduler logs, so request it once per code when that code's other jobs
have exited.

```bash
bash "$launch" verify --code bb144 --site "$site"
qstat -fx VERIFY_JOB_ID
```

For a measured continuation, keep the prepared lock and dataset and choose a
new attempt. `--max-shots` is the total target within each basis. Review the
job states, outputs and latest durable generation before each retry. The
wrapper checks previous receipts with `qstat -fx` and `qstat -f`. If scheduler
history has expired, confirm a job's terminal status in site accounting and
give that exact ID with `--confirmed-terminal JOB_ID`. Reconcile an ambiguous
submission without a job ID with site operators before starting another attempt.
An identical submission attempt returns the recorded IDs. Keep one work root
for the dataset and use the simulator's point writer and dataset initialization
locks for concurrent different points.
[OpenPBS job history](https://community.openpbs.org/t/possible-to-see-execution-node-upon-job-completion/2366)

```bash
bash "$launch" prepare --code bb144 --p 0.003 --site "$site" --offline \
  --attempt 2 --max-shots 512
qstat -fx PREPARE_JOB_ID
sha256sum --check --strict "$work/jobs/attempt-2/ready.sha256"
bash "$launch" submit --code bb144 --p 0.003 --site "$site" --attempt 2
```

Use the same workflow for the one-million-shot target after the profiling and
scientific gates. Change `--max-shots` during preparation; the submitted plan
records it. Leave a finished point's prior files and its receipts in place.
For changed installed implementations use a separate prepared work directory
after current jobs exit. The simulator reuses only compatible case prefixes.

## Measure resource use on compute nodes

Start with the editable two-CPU, 4 GiB pilot allocation. `execution.cpus`
includes the coordinator. The upstream launchers enforce the single-thread
environment for BLAS, OpenMP and Rayon. During the pilot measure worker and
BeamSearch sidecar memory together, plus the coordinator, writer, input
preparation and IPC. Compare scheduler and cgroup peaks against process-tree
RSS samples because shared pages, file cache and tmpfs have different accounting.
Collect `qstat -fx` receipts with `resources_used`, the cgroup memory peak
and file-cache counters available at the site, and node/ISA and filesystem
information. In a permitted profiling job, sample the coordinator's children
recursively with `psutil` while both early and long decoder paths run. Record
RSS and thread counts for the worker and sidecar individually, and record
construction separately from repeated decode. Use a separate one-worker sample
with a warm-up for comparable single-shot latency.

From a scheduled compute job, collect the native telemetry from the exact
point store reported in `preflight.json`. Preserve the execution receipt,
memory/CPU allocation, native fingerprints and the committed generation.

```bash
# Set point to the full point store path reported by native preflight.
jq '.runtime | {plan, observations, writer_peak_buffered_bytes}' "$point/progress.json"
```

The native observations include wall seconds, process CPU seconds, sampled
process-tree RSS, active descendants, result reservations, writer peak,
durable rows, Parquet bytes and file count. Use measured worst-case per-worker
and sidecar memory to size workers after reserving coordinator and writer
space; leave at least 20% of the allocation for headroom. Keep tuning on
`auto` until a measured limit justifies an override. If the site requires a
smaller envelope, the available controls are `execution.tuning.task_shots`,
`decoder_microbatch_shots`, `max_in_flight_tasks`, and
`storage.tuning.row_group_bytes`, `segment_bytes`, `writer_buffer_bytes`.
Measure segments across multiple checkpoints and across continuation. Check
transient compaction space and the resume/end-summary scan as well as the
steady-state disk bytes.

The initial target contains 104,000,000 decoder rows. At the native planning
floor of 256 bytes per row plus 128 MiB per active point, plan for about 28.05
GiB across the 26 points. The preflight plan may reserve more. Estimate actual
Parquet using measured committed bytes divided by committed rows for each
point, and extrapolate actual CPU hours from measured CPU seconds per committed
row. Estimate reserved CPU hours from measured wall seconds and requested
ncpus at the same worker count. Compare projected usage with the site's
quota and schedule reporting and large verification on compute nodes. Resource
admission and production timing remain subject to the measured site pilot.
