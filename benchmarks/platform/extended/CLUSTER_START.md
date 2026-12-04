# Run the extended BB72 pilot on PBS

The pilot uses real MERO, Relay, PriorTilt, BeamSearch and Tesseract engines on 64 shared BB72 Gong Z-memory shots. The continuation and fresh comparison use 128 shots each and a different CPU allocation for the continuation. The supplied production campaign is separate from this runbook.

## Stage the release

Use the research deployment bundle `qec-platform-extended-pbs.tar.gz` and its `.sha256` file from the release handoff. Transfer both files to a cluster directory visible to the compute nodes using an approved login host and path.

```sh
# Run on the machine holding the release artifacts.
release='/home/quantum_teresheys/workspace/qec-extended-control/artifacts/release'
scp "$release/qec-platform-extended-pbs.tar.gz" \
    "$release/qec-platform-extended-pbs.tar.gz.sha256" \
    'YOUR_LOGIN_HOST:YOUR_SHARED_STAGING_DIRECTORY/'
```

```sh
# Run on the login node, from the shared staging directory.
stage=$(pwd -P)
sha256sum --check qec-platform-extended-pbs.tar.gz.sha256 &&
    tar -xzf qec-platform-extended-pbs.tar.gz &&
    . "$stage/qec-platform-extended-pbs/revisions.env"
```

The bundle requires Linux x86_64 with the ABI, C library, C++ runtime and CPU features in its release and build receipts. The wheelhouse supplies the selected decoder and framework wheels. Set `QEC_BOOTSTRAP_PYTHON` to an absolute path to compatible CPython 3.12 on compute nodes. If the site requires a Python module or offline Conda, stage the compatible Python separately first and use its executable path. The prepare job creates a separate virtual environment and validates its files against the wheel identities and requirements.

Use the reviewed MERO branch for the launch scripts and the exact simulator and catalog revisions for the source checkouts. The bundle supplies the tested wheels. Their build revisions are recorded under `receipts/`, including the separate native source pin for the MERO wheel.

```sh
# Substitute the actual shared workspace root and an unused deployment directory.
workspace='/shared/YOUR_PROJECT'
deployment="$workspace/extended-pilot-deployment"
mkdir -p "$deployment"

# Fresh MERO checkout for this pilot.
git clone --no-checkout https://github.com/AKTKN/mero-bp.git "$deployment/mero-bp"
git -C "$deployment/mero-bp" fetch origin feat/extended-decoder-campaign
git -C "$deployment/mero-bp" checkout --detach "$MERO_RELEASE_REVISION"

# Existing framework and catalog checkouts can keep their current work and branches.
git -C "$workspace/qec-decoder-sim" fetch origin feat/extended-decoders
git -C "$workspace/qec-decoder-sim" worktree add --detach \
    "$deployment/qec-decoder-sim" "$SIMULATOR_RELEASE_REVISION"
git -C "$workspace/qec-benchmark-catalog" fetch origin feat/simulator-integration
git -C "$workspace/qec-benchmark-catalog" worktree add --detach \
    "$deployment/qec-benchmark-catalog" 06f02b22915da8e59ae7ab961a602fe740096f6f
```

The last four commands apply when the corresponding source checkouts exist. The installed environment, campaign and native code used on PBS come from the bundle. For the exact native sources, build receipts and research license scope, see the staged release manifest and wheel receipts.

## Configure the site once

```sh
launch="$deployment/mero-bp/benchmarks/platform/extended"
site="$deployment/site.env"
cp "$launch/site.env.example" "$site"
```

Edit the shell assignments in `site.env`. Set `QEC_BUNDLE` to the unpacked `$stage/qec-platform-extended-pbs` directory and choose separate paths for `QEC_ENVIRONMENT` and `QEC_RUN`. The run directory holds both datasets and should be on durable shared storage. Leave `QEC_SCRATCH` empty to use the runtime's scheduler scratch selection. Set the queue if required at your site. The example requests two CPUs for prepare and pilot, one for resume, and 4 GB per job. Paths with spaces are passed as single arguments. If your scheduler rejects spaces in job or log paths, choose site-approved paths for the run directory before preparation.

## Submit and check the jobs

Submit each command from the login node after the preceding job has finished successfully. For each returned job ID, check `qstat -fx JOB_ID` or the site's equivalent history command and the corresponding scheduler logs.

```sh
sh "$launch/submit.sh" "$site" prepare
sh "$launch/submit.sh" "$site" pilot
sh "$launch/submit.sh" "$site" verify-pilot
sh "$launch/submit.sh" "$site" resume 2
sh "$launch/submit.sh" "$site" fresh
sh "$launch/submit.sh" "$site" verify
```

The prepare job uses the bundle's portable `inputs/bb72/lock.json`, runs `qec-benchmark prepare --offline`, preflights the profiles, and uses `qec-benchmark submit --dry-run` to compile the pilot, continuation and fresh jobs. It records `installed.json`, module origins in `installed-modules.json`, and the hash checks in `ready.sha256` under `QEC_RUN`. Keep the run directory and prepared files at the generated paths. If changing the site profile or bundle, use a new run directory and prepare again.

The login helper uses `qsub -o LOG -e LOG SCRIPT` for compiled jobs. For preparation and verification it adds the requested job name, select resources, walltime and, when configured, queue. See `QEC_RUN/submissions/STAGE/attempt-N/qsub.argv` for the exact argument list, `job_id` for the scheduler ID, and `scheduler.out` and `scheduler.err` in the same directory for execution logs. Invoking the same stage and attempt returns its original job ID. After a submission error or uncertain response, check the scheduler and the saved `qsub.out` and `qsub.err` before choosing an unused attempt number. Run one writer per durable dataset.

The public reader verifies the 320-row prefix and saves `verification/prefix.json`. The final job verifies 640 rows in each 128-shot dataset and checks that truth, predictions, correction weights and per-shot metadata match exactly across fresh and continued execution. It also checks the original 64-shot prefix and writes `verification/final.json`. The fresh dataset is under `datasets/fresh` and the continued dataset is under `datasets/continued`.

The released wheelhouse and generated scripts passed the offline PBS rehearsal. Real scheduler execution awaits a working cluster login. [Pilot results](PILOT_RESULTS.md)
