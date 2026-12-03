# Smoke experiments and figures

Use the user-selected main pin in `configs/upstream_lock.json`, through the native external decoder factory. The package imports qec-decoder-sim. It does not vendor or replace its circuit providers, sampler, runtime, checkpointing or result storage. Model parameters remain exactly `configs/mero_default.json` throughout these smoke runs.

## Two execution tiers

| Tier | Surface | BB72 | Purpose |
|---|---|---|---|
| Minimal integration | d=3, rounds=3; p=.001,.003; xyz and z_only; 32 shots per point | standard Gong BB72, rounds=6; same p and views; 32 shots per point | Exercise real factory, both views, metadata and native committed storage |
| Figure smoke | d=3 and 5, rounds=d; p=.001,.002,.003,.005; z_only; 1024 shots per point | standard Gong BB72, rounds=6; same p grid; z_only; 1024 shots per point | Produce bounded per-round error-rate curves |

The figure tier contains 8,192 surface sample rows and 4,096 BB72 sample rows. These counts are deliberately small enough for smoke evaluation. Save actual error counts and intervals; a zero-error point remains a valid upper-bound measurement. Do not run a hyperparameter sweep or add other decoder implementations. An explicit user-requested larger run can reuse the same model/configuration after this acceptance stage.

Native root sampling seed is 20261203. MERO's independent decoder seed defaults to 2026120101. The default benchmark adapter uses syndrome-content IDs because the native decoder protocol receives no physical shot-ID argument. Record both seeds and that identity policy. The explicit-ID API remains available for numerical regression.

Use `configs/smoke_surface_minimal.yaml`, `smoke_bb72_minimal.yaml`, then `smoke_surface.yaml`, `smoke_bb72.yaml`. YAML paths are relative to the YAML file directory; `../runs/...` places results under the repository root. These generated run stores are ignored in Git. Compact aggregate results, reproducibility manifests and final figures belong under `artifacts/summary/` and `artifacts/figures/` and are committed.

## Standard circuits and execution

The surface config uses schema version 1 and `stim.surface_code.rotated_memory_z`, with all four declared circuit-noise knobs equal to p. The BB config uses schema version 2, `builtin.gong_bb_memory`, `codes:[bb72]`, `rounds:nominal_distance`, memory basis Z, `gong.ibm_circuit_noise.v1` and hzh=false. The full BB provider includes both detector types; the selected view is projected by the simulator. Preserve all 12 BB logical observables.

The default configured CPU budget is 2, which includes the coordinator on this native runtime and allows one worker. The user may set a larger outer budget explicitly once memory estimates are checked. Each MERO decoder remains one runtime thread. Do not confuse parallel compilation or agent count with decoder threads. Reuse the simulator's bounded task/microbatch and memory planning rather than choosing a batch size from all available RAM.

Keep detector storage and final marginal storage off for the sweep. Lazy-read committed result batches, aggregate once, and release them; do not concatenate all batches for plotting. The core still supports requested final marginals for individual diagnostic calls. No full trajectories are required.

## Metrics

For each shot, the endpoint block mismatch is `any(predicted_observables != actual_observables)`. Its count includes all evaluated shots, including unconverged ones. Let n be evaluated shots, e their observable mismatches, u the number with `mero_bp.converged=False`, and w the number with both convergence and observable mismatch. Save e/n, u, w, per-observable mismatch counts and iteration summaries separately. The simulator's generic convergence summary currently recognizes a Relay namespace; obtain u from the MERO metadata without renaming it.

The selected upstream standard uses different per-round definitions:

\[
q_{\mathrm{surface}}=\frac{1-(1-2P)^{1/r}}2,
\qquad P=e/n,\quad 0\le P\le\tfrac12,
\]

\[
q_{\mathrm{BB}}=1-(1-P_B)^{1/r},
\qquad P_B=e/n,\quad 0\le P_B\le1.
\]

The surface metric name is `logical_bit_parity_per_round`; BB is `logical_block_survival_per_round`. BB uses any-observable mismatch and no division by 12. Test stable `log1p`/`expm1` implementations, exact endpoints and r=1 against the inspected upstream example analyzers. Preserve raw endpoint probabilities and metric names in saved data.

Use two-sided 95% Clopper–Pearson intervals at the endpoint, then transform the endpoints with the same code-family formula. For a surface interval with upper endpoint above .5, set both transformed confidence bounds to None and retain the raw interval with reason "Raw interval exceeds 0.5", matching the pinned upstream summary schema. Do not silently clip it or retain only the lower transformed bound. With zero observed errors, show an upper-limit marker at the transformed upper confidence bound on the logarithmic plot; do not introduce an arbitrary pseudocount. Tests should include 0/n,1/n,n/n, r=1 and multiple-observable toy examples.

## Plot production

Implement a thin analyzer in the MERO repository. The upstream plotting examples contain fixed decoder lists and are not generic installed entry points; match their rsmf/metric conventions without copying a complete experiment application. Use `rsmf==0.2.1`, the checked RevTeX document class and `formatter.figure`, as documented in the pinned source. Create two panels, one surface and one BB72, with physical error probability p on x and the corresponding logical error rate per round on y. Use log axes, distinct markers for surface distances, confidence bars and readable labels. State each normalization in the caption.

Write vector `artifacts/figures/mero_smoke.pdf`, then rasterize that exact PDF to `mero_smoke.png` with `pdftocairo`. Keep plotting reproducible from saved aggregate data without decoding again. Do not substitute another plotting package if the required rsmf path has not been set up. Verify font sizes/figure dimensions from the installed formatter rather than relying on an older doc's aspect-ratio wording.

The parent must inspect the PNG/PDF for clipped labels, missing points, wrong normalization, bad zero-event handling, unreadable fonts and legend collisions. Final output includes the compact CSV/JSON, figures, a short smoke report, native run identifiers, parameter/config hashes and exact commands. No historical mechanism discussion or claimed competitor superiority belongs in the package.
