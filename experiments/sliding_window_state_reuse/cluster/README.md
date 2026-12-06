# PBS handoff for the paused BB144 stream study

The deployment lives at `$HOME/research/mero-bp/cluster/sliding-window-state-reuse`. The nearby research checkout and all existing jobs retain their own files and runtime. This folder contains an independent sparse GitHub checkout of the study branch, submission wrapper, runtime profile, immutable checkpoint in `inbox/`, wheels and logs. The coordinator restores the checkpoint into `outputs/` during the first compute-node allocation.

The job requests one node, 96 CPUs, 64 GiB, and 12 hours. It reserves one CPU slot for the coordinator and uses up to 95 one-thread native workers under a 48 GiB application limit. The runtime can reduce worker admission when measured memory requires it. The scheduler can choose any eligible single node. PBS allocation and container affinity are verified before execution.

## Submission commands

Run from the staged remote study directory. For a short dedicated admission check:

```bash
cd "$HOME/research/mero-bp/cluster/sliding-window-state-reuse"
/opt/pbs/bin/qsub -l select=1:ncpus=2:mem=8gb -l walltime=00:20:00 \
  -v SLIDING_MODE=preflight,SW_CPUS=2,SW_WORKERS=1,SW_MEMORY_GIB=4,SW_WALLTIME_SECONDS=900 \
  -o "$PWD/logs/preflight.out" run_sliding_window.pbs
```

The 96-CPU continuation verifies the same admission gate and finishes the frozen primary and diagnostic stages:

```bash
cd "$HOME/research/mero-bp/cluster/sliding-window-state-reuse"
/opt/pbs/bin/qsub -o "$PWD/logs/continuation.out" run_sliding_window.pbs
```

Capture the scheduler job ID and inspect its actual terminal status before resubmitting. Reuse this directory and immutable input checkpoint. Completed shards are validated and skipped. The current common prefix and exact completed ranges are stored in `outputs/main/completion_ledger.json` and `outputs/diagnostics/completion_ledger.json`. Job-specific admission receipts are under `outputs/pbs_receipts/`. The runner stops new work before walltime and drains its active source blocks into durable storage.

## Portable numeric admission

The shared SIF is executed through the site's existing `qec-exec`. A private venv inherits read-only shared dependencies. The exact sliding extension, exact simulator Python wheel, bit-identical Stim package and rsmf are installed once into that private venv inside a PBS allocation. The login node only receives code and the transfer bundle.

The cluster coordinator calls the original locked local worker, topology builder, sampler and checkpoint writer. It verifies the complete main manifest, native and simulator code fingerprints, exact Stim backend and fixed-block detector and truth witnesses. It replays a bounded selection of three saved physical shots, including all ten arms, before opening production work. If the host's logarithm produces different floating-point bits, the coordinator installs the exact saved channel-prior values for graph construction, validates their digest, and repeats the manifest and endpoint checks. A failed gate exits before writing decoder shards.

## Readout

After the job has reached a terminal state, transfer the staged `outputs/` to a separate local directory and verify it using the original environment. Export tables and rsmf figures from the installed analysis CLI.

```bash
$HOME/anaconda3/envs/qec-decoder-sim/bin/python -m mero_bp_sliding_ablation.cli \
  --root "$HOME/workspace/mero-bp/experiments/sliding_window_state_reuse" \
  --outputs /path/to/copied/outputs analyze
```
