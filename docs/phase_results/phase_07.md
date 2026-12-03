# Phase 7 — Native smoke sweeps and figures

The offline simulation wheel at MERO revision `407bfe093052d608a46dfc593bb7f3cc0326b9fa` used native simulator main `ab548e71034f02f7458d0dd035e20768a6c8b319`, Stim 1.16.0 and the selected defaults. Each standard 32-shot minimal grid completed 128 decoder rows across two p values and both detector views. Surface had one endpoint error and BB72 had zero. All twelve BB72 observable columns survived the provider, adapter and committed store.

The main smoke sweeps used the Z-only view with surface rounds equal to distance and six BB72 rounds. Each entry below is the observed endpoint error count out of 1,024 shots. All 12,288 figure rows completed without a nonconverged shot.

| Physical p | Surface d=3 | Surface d=5 | BB72 block |
|---:|---:|---:|---:|
| .001 | 1 | 0 | 0 |
| .002 | 2 | 1 | 0 |
| .003 | 7 | 1 | 13 |
| .005 | 20 | 13 | 65 |

Surface committed 8,192 rows, 83,210 Parquet bytes in 5 segments and 1,026,272 total durable bytes. The CLI ran for 6.95 s, with native sampled tree peak 341,942,272 B. BB72 committed 4,096 rows, 89,839 Parquet bytes in 7 segments and 5,559,841 total durable bytes. The CLI ran for 10.86 s, with native sampled tree peak 405,975,040 B. The native coordinator's reported durations were 5.97 s and 8.88 s. Figure sweeps used four CPUs including the coordinator and repeated the measured 16-shot task and microbatch size. These are smoke measurements and estimates at the configured shot counts.

The PDF uses a surface logical bit parity panel and a BB72 logical block survival panel with two-sided exact 95% intervals transformed per round. Downward glyphs indicate the confidence upper bounds at the three zero-error points. Vector PDF dimensions are 509.76 × 265.075 pt. The matched 180-dpi review PNG was rasterized from the PDF. Review identified competing log minor labels. The source renderer disables those labels and regenerated both files from the saved counts. The simulation wheel, committed rows and their hashes are recorded separately from the renderer identity.

```bash
for case in surface_minimal bb72_minimal surface bb72; do
  build/offline-release/bin/python scripts/run_native.py "configs/smoke_$case.yaml" \
    --pilot --receipt build/mero-release-wheelhouse/mero_deployment.json \
    --report "build/figure-$case-preflight.json" --revision 407bfe093052d608a46dfc593bb7f3cc0326b9fa
done
SOURCE_DATE_EPOCH=1796336265 FORCE_SOURCE_DATE=1 build/offline-release/bin/python \
  python/mero_bp/benchmark/analyze.py runs/surface_figure_smoke runs/bb72_figure_smoke
SOURCE_DATE_EPOCH=1796336265 FORCE_SOURCE_DATE=1 build/offline-release/bin/python \
  python/mero_bp/benchmark/analyze.py --plot-only --pdf build/mero_replot.pdf
cmp artifacts/figures/mero_smoke.pdf build/mero_replot.pdf
cmp artifacts/figures/mero_smoke.png build/mero_replot.png
```

Both `cmp` commands passed on the deterministic plot-only run. The independent reviewer recomputed coverage, diagnostics and intervals directly from committed Parquet. Push is blocked by the absence of a MERO-BP remote.

[Reproducibility manifest](../../artifacts/summary/mero_smoke_manifest.json) · [Counts and sample/model identities](../../artifacts/summary/mero_smoke.json) · [Vector PDF](../../artifacts/figures/mero_smoke.pdf) · [PNG](../../artifacts/figures/mero_smoke.png)
