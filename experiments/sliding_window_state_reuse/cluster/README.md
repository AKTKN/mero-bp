# PBS handoff for the paused BB144 stream study

The deployment lives at `$HOME/research/mero-bp/cluster/sliding-window-state-reuse`. The nearby research checkout and all existing jobs retain their own files and runtime. This folder contains an independent sparse GitHub checkout of the study branch, submission wrapper, runtime profile, immutable checkpoint in `inbox/`, wheels and logs. The coordinator restores the checkpoint into `outputs/` during the first compute-node allocation.

The job requests one node with 96 CPUs and 256 GiB. It reserves one CPU slot for the coordinator and uses up to 95 one-thread native workers under a 192 GiB application limit. PBS allocation and container affinity are verified before execution. The production profile omits a walltime request and an application deadline. Site-imposed scheduler limits still apply.

## Submission commands

Run from the staged remote study directory. For a short dedicated admission check:

```bash
cd "$HOME/research/mero-bp/cluster/sliding-window-state-reuse"
/opt/pbs/bin/qsub -l select=1:ncpus=2:mem=8gb -l walltime=00:20:00 \
  -v SLIDING_MODE=preflight,SW_CPUS=2,SW_WORKERS=1,SW_MEMORY_GIB=4,SW_WALLTIME_SECONDS=900 \
  -o "$PWD/logs/preflight.out" run_sliding_window.pbs
```

The 96-CPU continuation runs the admission gate and uses the enlarged primary target of 2,000,000 physical shots:

```bash
cd "$HOME/research/mero-bp/cluster/sliding-window-state-reuse"
/opt/pbs/bin/qsub -o "$PWD/logs/continuation.out" run_sliding_window.pbs
```

Capture the scheduler job ID and inspect its actual terminal status before resubmitting. Reuse this directory and immutable input checkpoint. Completed shards are validated and skipped. The current common prefix and exact completed ranges are stored in `outputs/main/completion_ledger.json` and `outputs/diagnostics/completion_ledger.json`. Job-specific admission receipts are under `outputs/pbs_receipts/`. Each completed shard is published durably. Aggregate ledgers refresh at most every 30 seconds during active commits and at exit. A stop signal or an optional `SW_WALLTIME_SECONDS` deadline stops new submissions and allows active blocks to drain. A scheduler kill can leave in-flight blocks to be repeated.

## Point and shot budget

The primary study uses one physical point, Gong BB144 Z memory at `p=0.003` with 48 extraction rounds and a `z_only` decoding view. Its ten paired arms use W6/F1/B256. Diagnostics reuse the first 10,000 physical IDs for eight alternative transfer arms and four ten-arm window/cap settings. The separate BB72 verification remains a recorded validation point.

The initial 200,000-shot plan was extended to 2,000,000 after the local pause, when physical IDs `[0, 104960)` were already available. The original manifest remains recoverable as `outputs/checkpoint_main_manifest.json`. The active manifest records the amended shot target, with the same physical model, global shot IDs, seeds, and ten-arm roster. The admission gate verifies saved sampler bytes against both targets, including the original terminal-block prefix. Configure a target between 200,000 and 2,000,000 with `SW_MAIN_SHOTS` before the first production launch. A subsequent job uses the same active target.

## Portable numeric admission

The shared SIF is executed through the site's existing `qec-exec`. A private venv inherits read-only shared dependencies. The exact sliding extension, exact simulator Python wheel, bit-identical Stim package and rsmf are installed once into that private venv inside a PBS allocation. The login node only receives code and the transfer bundle.

The cluster coordinator calls the original locked local worker, topology builder, sampler and checkpoint writer. It verifies the complete main manifest, native and simulator code fingerprints, exact Stim backend and fixed-block detector and truth witnesses. It replays a bounded selection of three saved physical shots, including all ten arms, before opening production work. If the host's logarithm produces different floating-point bits, the coordinator installs the exact saved channel-prior values for graph construction, validates their digest, and repeats the manifest and endpoint checks. A failed gate exits before writing decoder shards.

## Readout

Each 256-shot source block has `shot_metrics.parquet` for per-shot, per-arm endpoints and work counters, `window_iteration_histograms.parquet` for per-window aggregated counts, and a `receipt.json` with provenance and checksums. The final block can be shorter. Each stage stores its manifest, completion ledger, and resource summary as JSON.

After the job has reached a terminal state, transfer the staged `outputs/` to a separate local directory. Use the analysis code from this branch with the local Conda environment to export CSV summaries, a consolidated histogram Parquet, JSON metadata, the Markdown report, and rsmf figures in PDF and PNG.

```bash
cd "$HOME/workspace/mero-bp/experiments/sliding_window_state_reuse"
PYTHONPATH="$PWD/src" "$HOME/anaconda3/envs/qec-decoder-sim/bin/python" \
  -m mero_bp_sliding_ablation.analysis /path/to/copied/outputs
```
