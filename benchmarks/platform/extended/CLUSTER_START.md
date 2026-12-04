# Start an upstream decoder campaign on PBS

The first pilot runs 64 shared Gong BB72 shots through five installed decoders. It commits 320 rows to a durable dataset. The same environment can prepare a new BB144 research campaign or a campaign with a different source and decoder roster. The archived patched-engine release has its own runbook. [Historical archive workflow](CLUSTER_START_ARCHIVE.md)

## Check out the launch tools

On the login node, use a shared path visible to compute jobs. The simulator checkout supplies the generic launcher. The catalog and MERO source checkouts below are used for ordinary pip source installation. An offline installation can use their individual wheels.

```sh
project='/shared/YOUR_PROJECT'
sim_revision='ca3bab60a13f770c4afc274ccc0d0cd25d006d2f'
catalog_revision='06f02b22915da8e59ae7ab961a602fe740096f6f'
mkdir -p "$project"
git clone --branch main https://github.com/AKTKN/mero-bp.git "$project/mero-bp"
git clone --no-checkout https://github.com/AKTKN/qec-decoder-sim.git "$project/qec-decoder-sim"
git clone --no-checkout https://github.com/AKTKN/qec-benchmark-catalog.git "$project/qec-benchmark-catalog"
git -C "$project/qec-decoder-sim" checkout --detach "$sim_revision"
git -C "$project/qec-benchmark-catalog" checkout --detach "$catalog_revision"

sim="$project/qec-decoder-sim"
ext="$project/mero-bp/benchmarks/platform/extended"
launcher="$sim/scripts/cluster/pbs_campaign.sh"
site="$project/site.env"
cp "$sim/scripts/cluster/pbs_site.env.example" "$site"
```

Edit the site profile to select the Python environment and the site's queue and allocations. For a new venv choose the bootstrap Python already available on compute nodes. For an existing venv use its own `bin/python` path, including when that file is a symlink. Select exactly one interpreter. A Conda configuration uses `QEC_CONDA` and `QEC_CONDA_ENV`.

```sh
QEC_BOOTSTRAP_PYTHON='/shared/python/3.12/bin/python3.12'
QEC_PYTHON='/shared/YOUR_PROJECT/venv/bin/python'
QEC_PREP_CPUS=2
QEC_PREP_MEMORY=4gb
QEC_PREP_WALLTIME='00:30:00'
QEC_PREP_QUEUE=''
export CARGO_BUILD_JOBS=1 CMAKE_BUILD_PARALLEL_LEVEL=1
```

The local install used CPython 3.12.16 on Linux x86-64 with glibc 2.35. Use the package doctor from a compute-node shell to check your chosen interpreter and engine imports. The official Tesseract wheel needs a compatible native runtime. [Install guide and per-package requirements](https://github.com/AKTKN/qec-decoder-sim/blob/ca3bab60a13f770c4afc274ccc0d0cd25d006d2f/docs/development/package_first/INSTALL.md)

## Install into that environment

Build an independent BeamSearch wheel on a compatible build host with CPython 3.12 and a C++20 compiler. Transfer that wheel to `$project/wheels`. The build command uses the public pinned source and includes the license notices.

```sh
build_sim=/absolute/path/to/qec-decoder-sim
build_python=/absolute/path/to/python3.12
wheel_output="$PWD/beamsearch-wheels"
bash "$build_sim/scripts/cluster/build_beamsearch_upstream.sh" "$build_python" "$wheel_output"
```

For online installation on the cluster, leave `QEC_WHEEL_DIR` unset in `site.env`. Save these normal pip requirements beside the three checkouts as `$project/pilot.requirements.txt`. Relative paths are evaluated from that directory by the setup job.

```text
--index-url https://pypi.org/simple
--find-links ./wheels
--only-binary tesseract-decoder
-c ./qec-decoder-sim/docs/development/package_first/constraints-py312-linux-x86_64.txt
./qec-decoder-sim[benchmark]
./qec-benchmark-catalog
./mero-bp
relay-bp==0.3.0
tesseract-decoder===0.1.1.dev20261117025421
git+https://github.com/ionq-publications/PriorTiltDecoder.git@8eefd37d694b5942fe60ec6d5c82ce97f3d2a450#subdirectory=decoder
beam-search-decoder==0.1.0+upstream.5100dc0
```

For an offline installation, stage the individual wheels and dependencies using the install guide. Set `QEC_WHEEL_DIR` to the absolute wheel directory in `site.env`. Use package names in the requirements file.

```text
-c ./qec-decoder-sim/docs/development/package_first/constraints-py312-linux-x86_64.txt
qec-decoder-sim[benchmark]
qec-benchmark-catalog
mero-bp
relay-bp==0.3.0
tesseract-decoder===0.1.1.dev20261117025421
priortilt-rs==1.0.0
beam-search-decoder==0.1.0+upstream.5100dc0
```

The same shell-only setup command works for either file. It creates a venv when requested, runs the selected interpreter's pip, and checks requirements. Inspect the returned job ID with `qstat -fx JOB_ID` or the site's job history command. Use the scheduler logs under `$project/work/environment/setup/attempt-1` to confirm exit status before preparing a campaign.

```sh
sh "$launcher" setup "$site" "$project/pilot.requirements.txt" "$project/work/environment"
```

From an allocated compute shell, use the selected venv to check actual imports.

```sh
. "$site"
set -- qec-decoder-sim qec-benchmark-catalog mero-bp relay-bp priortilt-rs \
  beam-search-decoder tesseract-decoder
doctor="$sim/scripts/cluster/package_doctor.sh"
if [ -n "${QEC_PYTHON:-}" ]; then
  sh "$doctor" "$QEC_PYTHON" "$@"
else
  "$QEC_CONDA" run --no-capture-output -n "$QEC_CONDA_ENV" sh "$doctor" python "$@"
fi
```

## Prepare, submit and verify the 64-shot pilot

Copy the provided runtime to a writable site file. Set `scheduler.environment.executable` to `QEC_PYTHON`, or match the Conda profile, and set `storage.path` to a durable shared result directory. The template requests two CPUs including the coordinator and 4 GB per PBS job. The site allocation applies to setup, preparation and verification. This runtime controls simulation jobs. Use a separate result path for an independent experiment.

```sh
campaign="$ext/campaign_bb72_upstream_pilot.v4.yaml"
runtime="$project/runtime.bb72.pbs.yaml"
work="$project/work/bb72-pilot"
cp "$ext/runtime.package-first.bb72.pbs.yaml" "$runtime"
```

After editing the runtime, run these commands one stage at a time. Run prepare from the login node. The submitted job uses the installed simulator to prepare the lock, preflight the allocation and render the point scripts. For cached or portable inputs, add `--offline` to prepare. Inspect the preparation job through completion and confirm the hashes before submitting simulations.

```sh
sh "$launcher" prepare "$site" "$campaign" "$runtime" "$work"
sha256sum --check "$work/jobs/attempt-1/ready.sha256"
sh "$launcher" submit "$work"
```

Submit prints one shard and scheduler job ID per physical point. Wait for the BB72 job to finish with exit status zero and check the output for `complete: true` and 320 decoder rows. Run the small verification job and inspect its scheduler logs and counts.

```sh
sh "$launcher" verify "$site" "$runtime" "$work"
```

Verification uses the public reader and reports five complete cases with 64 shots apiece. The lock is under `$work/prepared`. The simulation jobs and logs are under `$work/jobs`, with preparation and verification logs under `$work/prepare` and `$work/verify`. The launcher records each submission request and job ID. If a request fails or its response is uncertain, consult the scheduler and saved logs before selecting a new `--attempt N`. Keep one writer per point store. [Independent scientific recount and continuation commands](README.md)

## Prepare another campaign or update one decoder

For a new study, copy a campaign and a runtime. Use a new work directory to prepare its own lock. Adjust the source, decoder settings, p values, rounds, root seed and stopping rules in YAML. The provided BB144 research template uses both detector views and three error rates. Its runtime example provides editable resource and durable path fields.

```sh
bb144="$project/runtime.bb144.pbs.yaml"
cp "$ext/runtime.package-first.bb144.pbs.yaml" "$bb144"
# Set the installed interpreter and the BB144 durable result path before preparing.
sh "$launcher" prepare "$site" "$ext/campaign_bb144_upstream.v4.yaml" \
  "$bb144" "$project/work/bb144-research"
```

Use the same submit and verify commands with the BB144 work directory when ready to run that planned study. For a fixed installation check use `campaign_bb144_upstream_pilot.v4.yaml` with a separate runtime and work path. It yields 160 decoded rows on 16 paired shots. Both views fit a 4 GiB execution budget in local testing. [Verified pilot results](PILOT_RESULTS_UPSTREAM.md)

Wait for jobs using an environment to finish before replacing a package in it. For an online local source update, save `./mero-bp` as the only line of `$project/mero-update.requirements.txt`. For a compatible individual wheel, put the wheel path in the file. With unchanged dependencies, use a separate setup request to force-reinstall just that package, then prepare the next campaign in a new work directory.

```sh
sh "$launcher" setup "$site" "$project/mero-update.requirements.txt" \
  "$project/work/mero-update" --replace
```

Use a regular setup job without `--replace` to resolve changed dependencies. The new lock records the new case implementation. A compatible durable store can retain both MERO case versions and reuse unchanged case prefixes. Analyze that store against each lock to read the corresponding cases by ID. The previous lock and dataset stay available for reading. Continuation with the previous implementation needs a matching environment.
