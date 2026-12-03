# Phase 6 — Bounded execution, profiling and offline installation

The final wheel uses strict Release interprocedural optimization when supported by the host compiler, with history slot arithmetic staged once per pass. The same inputs and IDs produced identical scientific fields in the timed comparisons, and standalone exact historical replay passed. On CPU 0 of the Intel Core i7-13700H, the 11-repeat public-batch median improved from 13.157 ms to 12.322 ms for 256 surface d=5, Z-only shots at p=.003. On 64 BB72 Z-only shots at p=.003, it measured 114.949 ms before and 115.745 ms after. The latter variation is within the trial spread. Timed decoder regions had one OS thread. The native Python coordinator can have auxiliary threads. [Full timing and resource data](../../artifacts/summary/mero_resources.json)

| Graph | Checks | Variables | Edges | Observables | Native owned bytes |
|---|---:|---:|---:|---:|---:|
| Surface d=5 Z-only | 72 | 301 | 566 | 1 | 60,358 |
| BB72 Z-only | 252 | 2,592 | 8,856 | 12 | 662,616 |
| BB144 reference | 936 | 8,784 | 30,672 | 12 | 2,249,340 |

`ctest --preset release` passed 6/6 with the final compiler settings, including an exact 9.01 s historical replay. The allocation test matched instrumented live capacity to the byte ledger, admitted a larger sparse graph using 3,105,901 owned bytes and verified zero allocator calls across 320 repeated short and capped shots. An understated cap and unrepresentable input dimensions were rejected before large reservations. The ASan/UBSan fast suite passed 5/5.

The final offline wheel passed `python -m pytest -q tests/python tests/integration tests/setup` with 64 tests and 13 subtests. Native checks reproduced 768 surface rows across CPU budgets 1/2/4 including coordinator, tasks 16/256 and microbatches 1/32. A deliberately slow native sink reached its independently tested task and byte ceilings. A killed worker, SIGTERM, and hard death immediately before and after a segment commit all resumed to exact coverage. The isolated compaction test preserved 32 rows while shrinking 8 files/29,488 B to 1 file/3,795 B. The analyzer counted 1,048,576 synthetic streamed rows with a traced peak below 512 KiB and rejected duplicate and incompatible runs.

## Bounded BB72 profile

The 128-shot p=.005 Z-only pilot ran with task 16, microbatch 16, four allowed in-flight tasks and three workers. Native execution took 5.50 s with concurrent verification work on the same host, approximately 23.3 shots/s including setup and finalization. Constructor, coordinator and worker high-water measurements were 101,007,360 B, 180,772,864 B and 178,921,472 B. Native workers peaked at one observed OS thread each; writer buffering reached 42,448 B and result reservations 34,688 B. The filesystem was ext4 and the bounded output used 17 files and 1,341,347 B, including two Parquet segments. The lazy scan took about 5 ms and the completed-run reopen about 350 ms with no tasks recomputed.

A separate profile-gated native run completed 128 rows with the exact 662,616 B per-instance cap. The measured 820,297,728 B admission envelope fit the 858,993,459 B ceiling in a 1 GiB allocation after 20% headroom. Profile tests refused stale identity, inadequate byte caps, CPU/memory oversubscription, unsafe scratch and insufficient disk space. This profile is limited to the measured case, host and maximum of 128 shots per run. [Measured launch profile](../../artifacts/summary/mero_bb72_profile.json)

## Reproduce

```bash
python scripts/build_wheelhouse.py --simulator-checkout ../../qec-decoder-sim \
  --revision 407bfe093052d608a46dfc593bb7f3cc0326b9fa --output build/mero-release-wheelhouse --jobs 2
(cd build/mero-release-wheelhouse && sha256sum -c SHA256SUMS)
python -m venv build/offline-release
build/offline-release/bin/python -m pip install --no-index --find-links build/mero-release-wheelhouse \
  'mero-bp[plot]' 'qec-decoder-sim[benchmark,analysis]'
build/offline-release/bin/python benchmarks/measure_decoder.py native bb72 --config configs/pilot_bb72.yaml \
  --shots 128 --cpus 4 --task-shots 16 --microbatch 16 --in-flight 4 \
  --run-dir runs/bb72_profile_pilot --output build/bb72-profile-measured.json
build/offline-release/bin/python scripts/run_native.py configs/pilot_bb72.yaml \
  --profile artifacts/summary/mero_bb72_profile.json \
  --receipt build/mero-release-wheelhouse/mero_deployment.json --preflight
```

The independent audit verified the installed wheel's native binary and source files outside the checkout and replayed all five historical fixtures. The wheelhouse contains 32 checksum-verified wheels and the deployment identity receipt. Push is blocked by the absence of a MERO-BP remote. [Receipt](../../artifacts/summary/mero_deployment.json)
