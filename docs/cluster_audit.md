# Merged-main integration and cluster audit

Inspected 2026-12-04: [`AKTKN/qec-decoder-sim/main@ab548e71034f02f7458d0dd035e20768a6c8b319`](https://github.com/AKTKN/qec-decoder-sim/tree/ab548e71034f02f7458d0dd035e20768a6c8b319). The source was fetched and inspected at this exact commit. The preceding setup targeted `feat/code-family-extension@81672c938bb7dc2c7fd3cfa9223eb44c83d3a3ae`. The numerical MERO specification and original regression fixtures are unchanged.

## 1. Integration conclusion

The existing external factory route remains suitable. `models.py`, `dem.py`, `sampling.py`, `serial.py`, `statistics.py` and the standard surface/Gong BB provider implementations are unchanged from the former pin. Main adds preflight, an analysis dependency extra, PBS allocation/scratch handling and runtime resource records. No upstream registry modification is required. The adapter still returns owned predictions, original-prior correction weights and `mero_bp.iterations`/`mero_bp.converged` metadata.

The revised design uses native scheduling, sampling and durable storage with additional MERO-side resource admission, bounded independent replicas and streaming analysis. It does not assume that bounded numerical workspace makes the complete simulator independent of campaign size. Resident prepared models, process replication, output copies, progress metadata, stored rows and restart scans are separately accounted for.

Sources: [model protocol](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/models.py), [main API](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/api.py). Detailed interface evidence is in `source_audit/main_integration_audit.md` and `api_contract.json`.

## 2. Observed properties and design responses

| Source-observed behavior | Consequence at scale | Required design response |
|---|---|---|
| Spawn workers; CPU budget includes coordinator; reusable point executors; library pools limited to one thread | Model/workspace resident memory is multiplied by workers and cases | Explicit measured process budget; one C++ runtime thread and one case/view per production run |
| Task count and reserved result bytes are both bounded; result reservation lasts through synchronous sink consumption | Slow storage produces backpressure rather than an unbounded result list | Reuse native transport; no second asynchronous queue |
| External factory uses a generic 16-MiB model allowance and 1-MiB/shot scratch term | MERO graph/history allocations are not known to the planner | Exact native byte ledger plus constructor/worker/coordinator measurements and prelaunch admission |
| RSS is observed and written to files | Observation does not reduce workers or enforce the budget | Do not describe `memory_limit` as an active RSS controller; retain a measured reserve and job/cgroup limit |
| `_prepare` retains all physical-point models/artifact strings before execution and computes policies as it goes | Coordinator preparation memory grows with number/size of points; earlier policies precede the final retained set | One physical point per production run; fresh process for each replica |
| Default native results are compact but owned copies exist at construction/IPC boundaries | O(task shots × observable width) transport memory persists | Account for copies; no unsafe reusable-workspace views |
| Writer buffer and Parquet iteration/compaction are bounded | Streaming storage works for long runs, but metadata and I/O still grow | Preserve native durability and stream the MERO analyzer |
| Every segment publication hashes the durable file twice | Logical file reads increase beyond output bytes written | Include publication reads in pilot accounting; local cache may reduce actual network traffic |
| Resume hashes all saved segments and decodes all rows; ending `run` scans rows for summary | Restart/finalization time grows with the individual run size | Bounded replica size chosen by measured restart/summary budget |
| `progress.json` retains segments/coverage and is fully rewritten each checkpoint | Manifest memory/write cost grows with fragmentation; worst-case cumulative metadata writes can be quadratic in segment count | Moderate checkpoint/segment sizes, bounded runs, quiescent compaction when measured necessary |
| Submitted/completed events are line-buffered per task | Tiny tasks increase event-log I/O even if Parquet is efficient | Begin with task 256 and microbatch 32 separately; validate task tail latency |
| Direct Python `run` does not enter `pbs_scratch`; CLI does | An import-based driver otherwise misses node-local scratch selection | Explicit native context or private resolved path in the MERO driver |
| Older family analyzer allocates full-shot truth arrays and seen masks | Analysis can dominate memory despite bounded decoder state | Streaming count reducer, coalesced intervals if needed, aggregate-cache per immutable run generation |
| Main has no summary-only persistence mode; `save_detectors=True` is rejected | Durable data remain O(total decoded shots) | Use compact native rows, bounded replicas and explicit retention policy; do not invent schema flags |

Sources: [resources](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/runtime/resources.py), [workers](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/runtime/workers.py), [coordinator](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/storage/coordinator.py), [old analyzer](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/examples/code_family/analyze.py), [streaming structural example](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/reproduction/common/analyze.py).

## 3. Quantitative bounds used in the design

Let T be native task shots and K observable count for one MERO case. The current native result reservation for the two scalar metadata fields is

\[
B_{\mathrm{result}}=5120+6T(13+2K)\quad\mathrm{bytes}.
\]

At T=256 this is 28,160 bytes for K=1 and 61,952 bytes for K=12, excluding the separately budgeted models, sampler/input, writer and process memory. This verifies that task metadata is small without asserting zero-copy transport. The sampling block is fixed at 256; automatic microbatch candidates are 1,4,16,32,64, while explicit microbatches may reach 256. The packed sample cache payload cap is 256 KiB per worker; temporary uncached blocks and model state are additional.

Final marginal detail is a separate term, 8BN bytes for B shots and N fault variables. For the audited BB72 xyz view N=16,164, one million final marginals require 129,312,000,000 bytes, or 120.43 GiB. The native adapter therefore always uses `get_detail=False`; detailed public batches have an explicit output-byte check and a chunk iterator.

The native Arrow row estimate for K=12, 64-character sample identity and case ID `mero_bp:z_only` is 139 bytes. This is an encoded-buffer planning estimate, not measured compressed Parquet size. One million rows correspond to approximately 139 MB of these row estimates before artifacts, logs, Parquet overhead and publication/restart reads. Real disk sizing uses the actual case identifier and a pilot's compressed bytes/row. Figures use count-level summaries and do not load these rows together.

With task 1, submitted/completed logging alone produces approximately 2S records for S shots. Task 256 reduces this to about `2 ceil(S/256)` records, excluding run/point/checkpoint/resource events and retries. A large task can prolong shutdown, so the final choice is constrained by measured tail latency as well as throughput.

Sources: [result/capacity formulas](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/runtime/resources.py), [row codec](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/storage/codec.py), model dimensions in `source_audit/config_and_contract_validation.json`.

## 4. Executed setup verification

Three bounded source-audit suites were run against this exact checkout. Their counts are reported separately because test selections overlap.

| Verification scope | Executed result | Interpretation |
|---|---|---|
| Models, DEM, external adapter loading, config, deterministic sampling | 61 passed | Native contract tests |
| Resource discovery/planning, sampling, PBS and spawned external-fixture workers | 18 passed; 3 deselected | Includes slow-sink backpressure, crash/retry and graceful stop/resume; native comparison-decoder dependencies excluded |
| Storage/codec/PBS-related selected tests | 19 passed; 1 deselected | Optional comparison-decoder-compiling preflight excluded |
| Actual source config/strict preparation | Four original smoke YAMLs and seven highest-p native view models passed | Real surface/BB72 provider and raw DEM conversion, finite positive LLR prior domain |
| Synthetic K=12 storage probe | 1,024 rows with writer budget 65,536 bytes | Real native store; no MERO decoding involved |

The storage probe reached 63,552 estimated buffered bytes, below the declared budget, and published eight segments totalling 94,760 bytes. It observed 16 publication checksum calls, eight resume checksum calls and 1,024 decoded rows during resume. Native compaction produced one segment of 74,484 bytes. Injected failures immediately before and after manifest publication recovered exactly 16 rows without duplication in the separate fault cases. Identical retry handling, conflicting retry rejection and reader/writer exclusion were also checked. These small compression/file numbers characterize the probe only.

The upstream worktree remains unmodified. `source_audit/` contains machine-readable source hashes, configuration/contract observations, test commands/results and storage probe results. The new setup helper tests and final archive integrity results are recorded in `setup_validation.md`.

## 5. Remaining implementation evidence

The C++ MERO core, native MERO factory, actual MERO RSS/throughput, offline wheel deployment and surface/BB72 figures are future implementation phases. The audit validates the target interface and identifies scale-dependent resource costs; it does not substitute a fixture decoder for real MERO measurements. The revised phase gates require the measured budget and bounded integration tests before a production profile is approved. Algorithmic defaults, first-valid stopping, binary64 arithmetic and original golden expectations remain fixed while resource limits are adjusted.

No upstream edit is needed for the bounded MERO integration designed here. Campaigns that must retain a single enormous native run or support distributed workers would need separately scoped upstream work, because the current reader/manifest/full-run validation behavior remains as audited. The delivered path uses the supported main interfaces and explicit finite run sizes.
