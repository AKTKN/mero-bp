# Sliding-window state reuse

**Validation passed; paired main study running locally.** The release gate includes both native CTest targets, 49 Python tests, 43 exact pinned-source kernel comparisons, and native replay on 26,048 reference windows. The production loader and its surface/BB72 smoke passed under their original pins. [Validation](docs/VALIDATION_REPORT.md)

- Debug reference BB72: 1,024 and 4,096 independent paired shots, both with strictly zero driver discrepancies. The W4/F1 and W3/F2 checks also agreed on 64 shots each.
- BB144 smoke: 256 physical streams over 18 arms. Exact-active endpoints and histogram bins matched dense parents on all streams. [Smoke figure archive](outputs/smoke_report/)
- BB144 pilot: 1,024 independent physical streams over ten primary arms, 10,240 verified endpoints. Four workers used 1,917.38 CPU s, 490.89 s elapsed and 591.47 MiB peak observed tree RSS.
- Optimized native main uses one thread per worker and a shared eight-core affinity, with a 32-shot microbatch. Independent exact replay measured 1.12–1.16× single-thread speedups. BB144 primary projection is about 11.5 h at ideal eight-worker utilization, with diagnostics additional. This is a projection, not measured completion time.
- The frozen main target is 200,000 joint physical streams and 2,000,000 decoder-stream evaluations. Diagnostic configurations add 480,000 decoder-stream evaluations on the first 10,000 physical IDs.

Current committed ranges are in `outputs/{main,diagnostics}/completion_ledger.json`. The local supervisor updates `outputs/pipeline_status.txt` and writes the current execution log to `outputs/pipeline.log`. On restart, reissue `bash scripts/run_to_completion.sh` from this directory. The supervisor proceeds through diagnostics, rsmf export and the reproduction bundle after the primary stage.
