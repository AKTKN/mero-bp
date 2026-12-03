# Phase 7 — Native surface/BB72 smoke experiments and rsmf figures

You are the parent implementation agent. The package, native external factory and numerical/performance gates must already pass. Execute the configured bounded smoke study with the fixed MERO defaults and produce reproducible figures from actual committed results. The goal is an operational decoder demonstration on the simulator's standard surface code and BB72, without adding alternative decoder implementations or tuning MERO to the smoke data.

## Read and delegate

Read `AGENTS.md`, `STATUS.md`, `docs/integration_contract.md`, `docs/python_api.md`, `docs/algorithm.md`, `configs/upstream_lock.json`, the checked-in smoke configurations, and the Phase 5–6 evidence. Verify the installed simulator revision agrees with the pin. Use the exact audited merged main commit; do not silently use a newer tip.

Assign one child to check configuration, circuit identity and resource bounds; one to independently implement/test the compact result analysis and metric calculations; and one to inspect native integration, metadata and eventual figure rendering. The parent controls experiment launches and verifies outputs. Do not run multiple resource-saturating experiments merely because several child agents are available.

## Use the native experiment path

Import `ExperimentSpec`, `run` and `open_run` from `qec_decoder_sim.benchmark`. Use the importable `mero_bp.integrations.qec_decoder_sim:create_decoder` factory and its raw-only `DecoderRequirements(decomposed=False)`. Reuse `dem_matrices(view.raw_dem)`. Do not add a custom DEM parser, sampler, multiprocessing scheduler, checkpoint database, or legacy Sinter path.

Preserve the exact standard circuit definitions:

- Surface: schema version 1, `stim.surface_code.rotated_memory_z`, declared distances and rounds, and the four explicit circuit-noise probabilities resolved from physical p. At the audited revision this remains the `PhysicalPoint` surface path; do not invent a schema-version-2 surface provider or unsupported root `analysis` key.
- BB72: schema version 2, `builtin.gong_bb_memory`, provider version 1, `codes: [bb72]`, `rounds: nominal_distance`, `memory_basis: Z`, `noise_profile: gong.ibm_circuit_noise.v1`, `hzh: false`. The standard code has 72 data qubits, 12 logical observables and six rounds. Let the provider build the full circuit and let the native view projection provide xyz or z-only detector rows.

Keep strict DEM options and the declared metadata schema. The factory receives already projected detector rows; it must not project again. It must not receive actual observable outcomes. Native `decode_batch` has no shot-ID argument, so use MERO's frozen content-derived-ID default. Explicit historical IDs are a standalone replay feature, not an available hidden native argument.

Use `get_detail=False` in all benchmark factories. Save iterations and convergence through the `mero_bp` metadata namespace, logical predictions, original-prior correction weight, and the native identity/provenance fields. Do not save full marginals or trajectories for all shots.

First run the checked-in minimal integration configurations. Then run the declared figure configurations without changing the p grid, shot policy or parameters after seeing outcomes. If the recorded bounded execution limit is reached, retain/resume the native run and report the exact incomplete ranges; do not manufacture points or silently lower the configured shot counts. Native execution already supports bounded workers, microbatch calibration, deterministic block sampling and resume identities. `execution.cpus` includes the coordinator; follow the audited interpretation. Do not oversubscribe internal threads.

## Check actual data integrity

Read results through `open_run(...).iter_batches(...)` and aggregate one committed batch at a time. Assert every expected case, p value, code/view and shot range is present, unique and has the configured count. Verify logical-prediction dimensions, correction weights, iteration ranges and bool convergence metadata. Use sample-set/case/shot IDs to check the serial-versus-process and interrupted/resumed reproducibility cases required by the integration phase.

Endpoint logical failure is the native observable mismatch, including every evaluated shot. Do not drop unconverged rows or automatically relabel every unconverged row as a logical mismatch. Count nonconvergence separately from `metadata['mero_bp.converged']`; at the audited pin the generic native helper only recognizes the Relay convergence namespace, so MERO needs this small additional aggregation. Do not impersonate Relay metadata.

Store block mismatch counts and per-observable mismatch counts, especially for BB72's 12 logical bits. Include total shots, iterations, nonconvergence, elapsed time and the exact configuration/source hashes. Keep sufficient statistics and compact outputs under the repository's results policy; large native stores remain in the configured ignored output location.

## Exact metric and interval calculations

Follow the pinned simulator's code-family conventions rather than applying one transform to both families:

\[
q_{\mathrm{surface}}=\frac{1-(1-2P)^{1/r}}{2},
\qquad 0\le P\le\tfrac12,
\]

where P is the one-logical-bit endpoint mismatch probability and r is the actual number of rounds. Its metric name is `logical_bit_parity_per_round`.

\[
q_{\mathrm{BB}}=1-(1-P_B)^{1/r},
\qquad 0\le P_B\le1,
\]

where P_B is the probability of any observable mismatch in a BB shot. Its metric name is `logical_block_survival_per_round`. Do not divide P_B by 12 or present it as a single-logical-qubit probability.

Use numerically stable `log1p`/`expm1` evaluation and exact endpoint handling. Compute two-sided 95% Clopper–Pearson intervals with `scipy.stats.binomtest(k,n).proportion_ci(method='exact')`, then transform each endpoint within the applicable domain. If a surface interval extends above 1/2, match the pinned upstream summary schema: set both per_round_ci_low and per_round_ci_high to None, retain the raw endpoint interval, and record reason "Raw interval exceeds 0.5". Never clip it or retain only the lower transformed bound. Use synthetic counts to compare the analyzer with the upstream example functions.

Zero-error points are upper limits on a log plot. Draw an upper-limit glyph from the transformed confidence bound; do not introduce pseudocounts. Label each panel's per-round metric and memory basis so the two conventions remain explicit.

## Plotting and inspection

The upstream surface/family analyzers are fixed-release example scripts with hard-coded cases, not a generic installed plotting API. Implement only a small MERO analyzer over native committed results, reusing native endpoint counting and matching the audited transforms. Do not copy an entire analyzer or another simulation engine.

Use pinned `rsmf==0.2.1`, the audited `rsmf.setup(r'\documentclass[twocolumn,10pt]{revtex4-2}')` style, and `formatter.figure(...)`. Verify actual figure dimensions. Ensure the required TeX and rasterization tools work before starting the final run. Plot physical error probability versus the appropriate logical error rate per round on logarithmic axes, with confidence bounds, code/round/view labels and readable legends. Use separate surface and BB72 panels because their metrics differ.

Save a vector PDF. Rasterize that exact PDF with `pdftocairo` into the review PNG so the preview reflects the delivered vector output. Also save the minimal aggregate data and a deterministic plot-only command that recreates both files without decoding again. Inspect the actual rendered image for missing points, incorrectly transformed values, clipped labels, unreadable fonts, bad legends and misleading zero-error markers. The parent and independent reviewer should both inspect the final output.

## Required outputs and phase transition

Write `docs/phase_results/phase_07.md` containing actual commands, simulator/package pins, sample/model/configuration hashes, points completed, shot/error counts, convergence/iteration summaries, resource measurements, plotted metric names and file hashes. Update `STATUS.md`, affected example/module documentation and `docs/decisions.md`. Keep the result report factual; a small smoke sweep is not a new accuracy benchmark claim against methods that were not run.

After the parent verifies all gates, commit the intended code/configuration/docs, compact sufficient statistics and figures and push to the configured MERO repository branch. Follow the authorized blocked-push procedure if needed. Proceed to Phase 8. User acceptance is still pending.

## Merged-main and cluster gate

Use the bounded measured execution profile from Phase 6. Run only the requested smoke/figure tiers here; cluster YAMLs and replica generation are future scale templates. Aggregate native batches incrementally with fixed-size counters/histograms; avoid all-shot truth arrays and seen flags. Reuse aggregate files for plotting, preserving native sample/case identities and rejecting duplicated replica coverage. Produce real output and record observed RSS, counts, disk bytes/files and end-summary/restart cost on the bounded run.
