# Gong BB72 reference validation

The pinned Gong driver and the independent Python temporal driver agreed on all 1,024 paired conformance shots and all 4,096 separate numerical sanity shots. Both used the installed `ldpc.BpOsdDecoder` 2.4.1 for the reference gate with minimum sum, scaling 1.0, a BP cap of 200 and OSD_CS order 10. The BB72 [[72,12,6]] Z-memory point has p=0.004, six source repetitions, seven detector blocks including final readout, real columns (`method=0`), and shortening disabled.

The harness reads the Gong commit `05d6b1f478f2b044effdc7477278647dfb99db07` directly from Git objects. Its instrumented source removes the top-level example call and optional plotting/Cython imports, relocates the remaining imports into an isolated package, replaces sampling with the common fixed vectors, and records data at the plan, window, and final boundaries. The pinned source's decode, column-region organization, commitment, and residual computations are preserved. The exact instrumentation patch and digest are in the compact fixtures. [Instrumented driver diff](../tests/fixtures/reference/gong_reference_driver.patch) · [Pinned upstream driver](https://github.com/gongaa/SlidingWindowDecoder/blob/05d6b1f478f2b044effdc7477278647dfb99db07/osd.py)

The simulator's full physical BB72 model has 432 detectors. Selecting the 252 semantic Z detectors leaves the same expanded circuit as the upstream single-sector reference after normalizing detector annotation coordinates. Both routes retain all 12 logical observables. Each input came from one full-DEM fixed 256-shot source block and used the simulator's explicit detector map to project Z rows. Distinct block seeds separate IDs 0–1023 and 1024–5119 while keeping the sample model and Stim identity fixed. The selected reference H is 252 × 2,232 and O is 12 × 2,232. The independent converter reproduces additive float64 priors and first-occurrence signature IDs, then orders the columns by first and last block and original ID to match the source driver's region ordering. The main physical graph uses exact XOR merging.

For each paired run the harness checked the global and window H/O arrays, prior bit patterns, source column and detector IDs, residuals supplied to each window, committed corrections, retiring residuals, final correction, all observable predictions, and the syndrome/logical failure flags. Observable truth enters the common upstream evaluator and the independent evaluator after decoding. The independent commit oracle also checks incremental GF(2) against direct matrix multiplication, including a forced invalid prefix that remains sticky after all later commits validate.

## Completed runs

| Profile | Source shot IDs | N | Window commits | E | U | W | F | Mismatches |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Debug W3/F1 | 0–255 | 256 | 1, 1, 1, 1, 3 | 8 | 0 | 8 | 8 | 0 |
| Conformance W3/F1 | 0–1023 | 1,024 | 1, 1, 1, 1, 3 | 39 | 0 | 39 | 39 | 0 |
| Independent sanity W3/F1 | 1024–5119 | 4,096 | 1, 1, 1, 1, 3 | 169 | 0 | 169 | 169 | 0 |
| W4/F1 check | 0–63 | 64 | 1, 1, 1, 4 | 2 | 0 | 2 | 2 | 0 |
| W3/F2 check | 0–63 | 64 | 2, 2, 3 | 1 | 0 | 1 | 1 | 0 |

E is block observable mismatch. U is any invalid retiring-check commit. W counts mismatches with U=0 and F counts the union of E and U. The 1,024-shot block E and F estimates were 3.8086%, with a 95% Clopper–Pearson interval of 2.7220–5.1699%. The independent 4,096-shot estimates were 4.1260%, with an interval of 3.5376–4.7809%. The source transformation `1 - (1 - F/N)^(1/6)` gives 0.6451% and 0.6998% per extraction repetition, respectively. The upper block U bounds were 0.3596% and 0.0900%. The compact results retain all endpoint counts, interval endpoints after the source transformation, and exact window counts. The two geometry checks reused the stated subset. [Compact reference results](../tests/fixtures/reference/reference_bb72_results.json)

The ordinary gate took 51.88 seconds, including 12.42 seconds for exact conformance and 35.57 seconds for independent sanity, using three single-thread workers on a four-CPU affinity. Both drivers executed 52,096 oracle window decodes in the ordinary gate and its geometry checks. The 256-shot debug run took 7.96 seconds separately. The optional BB144 method-1 notebook anchor was skipped.

The Python tests covered shorter terminal flushing with W3/F2 and a terminal commit shorter than F with W5/F4, all-visible single-window flush, invalid causal buffer/stride rejection, signed prior-mode handling for observable-only variables, shuffled semantic detector IDs, absence of future observations, reproducible fixed source-block projection, and retained fixture checksums. The broader W5/F4 toy isolates a limitation of the pinned source's unconditional terminal `anchors[top_left + F]` access when fewer than F blocks remain at terminal flush. The ordinary Python test run passed 31 tests.

## Compiled commit path

The compiled window engine replayed the independently selected OSD candidates for all 26,048 windows, including 5,120 conformance and 20,480 independent sanity windows. Native detector and variable IDs, CSR edges, prior LLR bits, precommit residuals, committed corrections, postcommit residuals, retiring-check failure counts, and accumulated observable masks all agreed exactly. Native replay invoked no additional OSD solves and left the native BP iteration count at zero, so it validates graph preparation and commitment separately from native inference arithmetic. The run exited 0 in 35.87 seconds. The loaded extension SHA-256 was `3bdec20c37b42f7b064aac85ddd86ed0056abb4d575461026aeb21bd7acbb178`. [Compiled gate results](../tests/fixtures/reference/reference_bb72_native_results.json)

## Reproduction

Run from the isolated experiment directory using the selected existing Python environment. The checkout argument only supplies the pinned Git objects.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
python -m mero_bp_sliding_ablation.reference_harness \
  --source "$HOME/workspace/qec-decoder-sim/DonotSync/SlidingWindowDecoder" \
  --output outputs/reference/reproduction --workers 3 --stage all --batch 128
PYTHONPATH=src python -m pytest -q tests/python/test_temporal_model.py
```

Pass `--native-plan` with the built experiment extension to replay the same candidate through the compiled commit path. Pass `--fixtures tests/fixtures/reference` when explicitly regenerating the compact reference model, paired input fixture and instrumentation patch. The saved inputs include packed detector and logical truth arrays for the 1,024-shot gate. The independent sanity IDs can be regenerated from the stored fixed-block identity. The SHA-256 checks identify the pinned circuit, ordered additive probabilities used to compute reference LLRs, and every compact reproduction fixture. [Fixture manifest](../tests/fixtures/reference/reference_bb72_fixture_manifest.json)
