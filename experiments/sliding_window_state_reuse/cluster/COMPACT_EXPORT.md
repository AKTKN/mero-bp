# Compact scientific export

The compact exporter uses the committed Parquet files from the sliding-window study. Each arm is streamed into a bounded, disk-backed endpoint index and reduced by physical shot ID. Workers audit disjoint shard ranges. Checksums, the complete row roster, physical truth, histogram denominators, and window counters are checked before summary publication.

The study input is `$HOME/research/mero-bp/cluster/sliding-window-state-reuse/outputs`. Deploy this code into the dedicated `postprocess/repo` sparse checkout under the study. Put the verified Git revision in `postprocess/source_revision.txt` and the archived BB72 validation receipt at `postprocess/bb72_reference_receipt.json`. The export job reuses the existing private Apptainer runtime. It stores its own logs and results under `postprocess`.

## Pilot and complete aggregation

Run the small audit first on a PBS compute node.

```bash
cd "$HOME/research/mero-bp/cluster/sliding-window-state-reuse/postprocess"
/opt/pbs/bin/qsub -l select=1:ncpus=4:mem=8gb -l walltime=00:20:00 \
  -v EXPORT_MODE=pilot,EXPORT_CPUS=4,EXPORT_WORKERS=3,EXPORT_MEMORY_GIB=6 \
  -o "$PWD/logs/pilot.out" \
  repo/experiments/sliding_window_state_reuse/cluster/run_compact_export.pbs
```

The pilot audits two committed blocks per available stage. It independently recounts physical IDs, truth mismatches, commit outcomes, iteration histograms, and measured edge work from raw rows. A clean pilot manifest and a successful terminal state of the simulation are required to launch the full aggregation. The full defaults use 12 CPU slots, 10 audit lanes, and a 32 GiB PBS allocation.

```bash
/opt/pbs/bin/qsub -o "$PWD/logs/full.out" \
  repo/experiments/sliding_window_state_reuse/cluster/run_compact_export.pbs
```

If the simulation is still running after the pilot passes, PBS can hold the full export with `-W depend=afterok:SIMULATION_JOB_ID`. The full audit verifies the target count and complete ledger for each stage. The exporter validates the input receipts and publishes its file checksums, a data dictionary, and a compact archive. The archive lives at `postprocess/full/sliding_window_analysis_export.tar.gz` alongside a detached archive checksum. Only these compact outputs need workstation transfer.

## Statistical grain

The source contains per-shot endpoints with observable masks and actual edge counters, plus integer-frequency histograms by physical window position. This preserves exact one-window marginals and shot-level paired work, with explicit censoring at failed iteration caps. The completion manifest and receipt retain which hypotheses can be assessed from these marginals. Ordered window trajectories would be required for general first-failure, serial correlation and backlog analyses.
