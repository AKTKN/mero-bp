# Engineering decisions

| ID | Decision | Reason/evidence |
|---|---|---|
| D01 | Implement MERO-BP only | User requested one decoder package; historical variants are outside scope |
| D02 | Freeze default H-X/S61 arithmetic | Selected original source plus data-only golden regression; see algorithm/numerics |
| D03 | C++17 core, pybind11/scikit-build-core Python package | Standalone numerical tests, modular debugging, native batch loop and conventional wheels |
| D04 | Single-threaded reusable workspace per instance | User runs outer multiprocessing; avoid hidden thread/memory multiplication |
| D05 | Owned sparse topology, check-major order, original variable IDs | Correct shape/domain mapping and reproducible floating-point/RNG behavior |
| D06 | Positive finite LLR core domain, explicit prior units | Matches the selected algorithm; no silent epsilon or probability clipping |
| D07 | Default ID from stable syndrome hash; optional explicit IDs | Native external decoder protocol does not receive physical IDs; default must be batch invariant; explicit IDs preserve historical replay |
| D08 | Native `module:factory` integration on pinned merged main | User updated the target on 2026-12-04; reuse native sampler/storage/providers/runtime |
| D09 | Raw DEM, original-prior correction cost, namespaced metadata | Actual native descriptor/result contract; all logical observables preserved |
| D10 | No all-shot trajectories; default no marginals in native runs | User's bounded-memory goal; standalone get_detail supplies final R only |
| D11 | Scalar correctness before measured optimization | Long iterative trajectories depend on operation order and signed zero |
| D12 | Per-family upstream metric and thin rsmf analyzer | Surface parity normalization and BB block-survival normalization differ at the selected pin |
| D13 | Parent gates and commits/pushes each phase | Explicit user workflow; no repeated confirmation for authorized phase transitions |
| D14 | Final state awaits user acceptance | User reviews actual integration and figures before completion |

Append a dated decision only for a material change. State its scope, evidence, affected contract/tests and reason. Do not silently edit the algorithm to satisfy a failing test. Do not maintain a chronological transcript of routine coding in this file.

## 2026-12-04 main/cluster decisions

D15: Keep numerical rules and fixtures; change the simulator pin and engineering integration. D16: Require a matching measured resource profile because main's external estimate is generic and RSS telemetry is not an enforcer. D17: Bound runs to one point/view/case and independently seeded replicas to limit preparation, progress metadata and full-run scans. D18: Preserve native durability and compact per-shot storage; aggregate incrementally. D19: Supply separate new-project and non-destructive migration prompts. D20: Add bounded public I/O, optional native workspace cap and exact owned-byte accounting as resource controls, independent of algorithm parameters.

D21 (Phase 0): Use the provided CPython 3.12 Conda environment and the adjacent exact simulator pin. Byte comparison against the installed package established source identity before native coding. Initialize extracted MERO sources on local main and retain phase commits while the remote is pending.

D22 (Phase 1): Use canonical CSR with checked uint32 column/edge IDs and uint64 offsets. The variable permutation uses the check-major edge indices, preserving the specified accumulation order without duplicating messages.

D23 (Phase 2): Share equal-window marginal history values and keep both ordered sums. Use chronological block statistics for window equal to period and slot-major rolling node summaries otherwise. Both paths were compared against independent window/history oracles.

D24 (Phase 3): Keep one flooding workspace and one common shot implementation for single and batch calls. Planning checks retained native buffers before construction and accounts for their actual capacities. Explicit nonfinite errors cover extreme finite overrides without changing the historical trajectories.

D25 (Phase 4): Build the binding's exact-size owning arrays before releasing the GIL. Return read-only arrays and use a native single-shot layout to retain ownership across NumPy versions. Check result and staging bytes separately so bounded chunking works with borrowed, strided and packed inputs.

D26 (Phase 5): Verify the pinned simulator by installed package bytes and report native preflight separately from measured admission. The runner supplies only a resource cap through the environment and restores it. Sampling identity, raw mechanism order and durable run ownership remain with the native APIs.

D27 (Phase 6): Enable tested strict Release interprocedural optimization when supported. On the local paired probe it improved the surface public batch median by about 6%, with BB72 differences inside the observed timing spread. Measured admission ties the resource envelope to an exact wheel/model, and preserves additional space for runtime buffers and file cache.

D28 (Phase 7): The verified figure grids use the measured native task geometry and separate endpoint transformations for surface parity and BB72 block survival. Suppress automatic log minor tick labels and use the simulation source timestamp for reproducible TeX metadata. Record the plotting source hash alongside the originating simulation wheel and native runs.

D29 (Phase 8): Keep the exact simulation wheel and the source renderer identities in the figure manifest. Write compact count CSVs with LF line endings so the recorded SHA-256 is stable across checkouts.

## Serial / Layered study, 2026-12-13

D30. The requested schedule study is opt-in. Its horizontal delta-sum control
and continuation API are separate from the accepted prefix/suffix MERO engine.
Independent single-thread processes share the read-only input blocks. A single
worker handles each matched set of shots. The evaluator checks every candidate
using sparse row products. Truth is unavailable to the online policy.

D31. Use a common cap of 256 sweeps for study arms, including 128 before an NC
schedule change, and at most 128 additional sweeps after a flagged valid solution.
The supplied experiment design fixes the intervention length and leaves the
baseline cap open. Preserve both the author and Gong detector orders as controls.
Use the authored BB144 circuit and a uniform retuning on the GB102 noise locations.
See [model provenance](modules/study_models.md) and [protocol](../benchmarks/serial_layered_study/protocol.py).

D32. The predeclared v2 policy uses five-level memory, time-block-preserving
layers and a check-serial switch. A Decimal log1p evaluation made the score
portable without changing the frozen gates. Retain this specification for
the Test comparison despite the negative result for post-convergence
continuation. Publish the full ablations and count first-MC shots once
across the 17 interventions. See the [Test report](research/serial_layered_final_report_ja.md).
