# Persistent-state sliding-window decoding experiment

This independent package runs source-audited standard min-sum, PriorTilt and relay-BP on causally restricted Gong detector graphs. It compares overlap-message initialization, clock continuation and auxiliary-history reuse. The primary BB144 setting is p=0.003, Z-memory on a full physical circuit, z_only view, 48 repetitions, W=6/F=1, and a 256-sweep window cap. The 49 detector blocks produce 44 decoding windows per complete physical stream. Each experimental arm sees the same physical detector and observable samples.

[Specifications](specs/) · [Graph and commit contract](docs/GRAPH_AND_COMMIT_CONTRACT.md) · [State and clock contract](docs/STATE_AND_CLOCK_CONTRACT.md) · [Numeric details](docs/ALGORITHMS.md) · [Current status](STATUS.md)

## Install and validate locally

Open the experiment directory in WSL and activate the existing environment. The adjacent qec-decoder-sim install must expose the pinned public Gong, matrix and sampler APIs. Install ldpc 2.4.1 for the reference check. Compiler and package identities appear in [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json).

```bash
conda activate qec-decoder-sim
cd ~/workspace/mero-bp/experiments/sliding_window_state_reuse
CMAKE_BUILD_PARALLEL_LEVEL=2 python -m pip install --no-build-isolation --no-deps .
cmake -S . -B .build/validation -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSLIDING_BUILD_TESTS=ON -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
python -m mero_bp_sliding_ablation.cli reference \
  --source "$HOME/workspace/qec-decoder-sim/DonotSync/SlidingWindowDecoder" --workers 3
python -m mero_bp_sliding_ablation.cli validate
```

The reference command reads pinned Git objects even when the local Gong checkout has other modifications. It compares the upstream and experiment cold drivers, and replays the same candidates through the native plan and commit loop. The reference BP-OSD instance is scoped to the validation harness. Existing sample fixtures are under `tests/fixtures/reference/`.

## Run, checkpoint and resume

```bash
python -m mero_bp_sliding_ablation.cli run smoke --cpus 8 --microbatch 32
python -m mero_bp_sliding_ablation.cli run pilot --cpus 8 --microbatch 32
python -m mero_bp_sliding_ablation.cli run main --cpus 8 --microbatch 32
python -m mero_bp_sliding_ablation.cli run diagnostics --cpus 8 --microbatch 32
```

`run all` executes these stages. The main target is 200,000 physical streams across ten paired arms. The diagnostic target reuses the first 10,000 physical IDs across eight nonduplicate transfer variants and four ten-arm W/B checks. The launcher projects runtime after the pilot and records each staged result. Workers process whole 256-shot source blocks, each as bounded native microbatches, with one decoder thread per worker. The coordinator owns checkpoint publication. The default aggregate RSS budget is the smaller of 4 GiB and half the detected available memory.

Reissue the same command and path to resume after interruption. Physical samples, arm parameters, control keys, and target shots remain locked. Independent execution can change CPU count and microbatch size while retaining science identity. Touched completed shards are checked against their SHA-256 before new work is admitted. `--max-new-blocks` permits a checkpoint rehearsal and `--walltime-hours` stops submitting work at the requested time and drains active blocks.

## Readout and reproduction bundle

```bash
python -m mero_bp_sliding_ablation.cli analyze
python -m mero_bp_sliding_ablation.cli archive
```

Stage outputs are under `outputs/{smoke,pilot,main,diagnostics}/`. Each completed shard contains compact endpoint and per-window histogram Parquet plus a receipt. Analysis reports estimates on the common contiguous prefix, preserves actual ranges and labels the separate physical cohorts. It writes rsmf PDF/PNG, CSV, aggregated Parquet and an English report under `outputs/report/`. The reproduction ZIP includes sources, configurations and fixtures, the committed compact results, reports, figures and checksums.

The native live workspace retains the current and preceding window buffers. Precomputed, shared sparse window graphs duplicate overlap: their finite-source retention grows with both the stream and window width. This retention is measured separately from live workspace. The sampler can regenerate large source streams from frozen physical identity, fixed block geometry and the recorded Stim version.

After the independent pilot and integrated validation are recorded, `bash scripts/run_to_completion.sh` resumes the remaining frozen native stages, renders the report and writes the bundle. It uses eight fixed CPU slots and one native kernel thread per worker. See `outputs/pipeline_status.txt` and the stage completion ledgers for progress. The main/diagnostic launcher allows a worker in each of the eight slots because the pilot coordinator spent almost all its time waiting for native blocks.

## PBS continuation

The separately staged [PBS handoff](cluster/README.md) uses the same native worker and immutable main run manifest. It validates binary portability and the paused data before admitting any continuation.
