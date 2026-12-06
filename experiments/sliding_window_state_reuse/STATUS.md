# Sliding-window state reuse

**Local study paused at a verified checkpoint. The 96-CPU PBS continuation is staged.** The release gate includes both native CTest targets, 49 Python tests, 43 exact pinned-source kernel comparisons, and native replay on 26,048 reference windows. The production loader and its surface/BB72 smoke passed under their original pins. [Validation](docs/VALIDATION_REPORT.md)

- Debug reference BB72: 1,024 and 4,096 independent paired shots, both with strictly zero driver discrepancies. The W4/F1 and W3/F2 checks also agreed on 64 shots each.
- BB144 smoke: 256 physical streams over 18 arms. Exact-active endpoints and histogram bins matched dense parents on all streams. [Smoke figure archive](outputs/smoke_report/)
- BB144 pilot: 1,024 independent physical streams over ten primary arms, 10,240 verified endpoints. Four workers used 1,917.38 CPU s, 490.89 s elapsed and 591.47 MiB peak observed tree RSS.
- Optimized native main uses one thread per worker and a shared eight-core affinity, with a 32-shot microbatch. Independent exact replay measured 1.12–1.16× single-thread speedups. BB144 primary projection is about 11.5 h at ideal eight-worker utilization, with diagnostics additional. This is a projection, not measured completion time.
- The original main target was 200,000 joint physical streams. The prepared PBS continuation extends it to 2,000,000 joint physical streams and 20,000,000 decoder-stream evaluations. Diagnostic configurations add 480,000 decoder-stream evaluations on the first 10,000 physical IDs.

The local runner drained submitted work and exited with status 130 on 2026-12-06 at 09:15:52 JST. Its main ledger contains 410 contiguous blocks on physical IDs `[0, 104960)`, covering 104,960 physical shots and 1,049,600 decoder evaluations. This leaves 1,895,040 primary shots at the enlarged target and the full diagnostic stage.

The checksummed transfer archive is staged at `$HOME/research/mero-bp/cluster/sliding-window-state-reuse/inbox/checkpoint.tar` on the cluster. A separate local restore passed bitwise sampler checks on six physical blocks and matched native outputs for three saved shots across all ten arms. The cluster admission reproduces these checks before executing either stage. [PBS configuration and submission commands](cluster/README.md)

The cluster job is unsubmitted. The default allocation is one 96-CPU node with 256 GiB and a 192 GiB application limit. The production profile supplies no walltime request or application deadline. The checkpoint archive contains the original scientific manifest and validation gate. Local progress and resource receipts remain under `outputs/main/`, `outputs/pipeline_status.txt`, and `outputs/cluster_stage/`.
