# Smoke artifacts

- `summary/mero_smoke.json` and `summary/mero_smoke.csv` contain sufficient statistics for the fixed standard surface and BB72 runs. The JSON also records native provenance and committed generations.
- `figures/mero_smoke.pdf` is the vector pair of rsmf panels. `mero_smoke.png` is rasterized from that PDF.
- `summary/mero_deployment.json` records the exact released wheel and package hashes. The offline wheelhouse lives under `build/mero-release-wheelhouse`.
- `summary/mero_bb72_profile.json` and `summary/mero_resources.json` describe the bounded local hardware pilot.

Raw per-shot Parquet remains under the ignored `runs/` directories. Replot from sufficient statistics with `SOURCE_DATE_EPOCH=1796336265 FORCE_SOURCE_DATE=1 python python/mero_bp/benchmark/analyze.py --plot-only`.
