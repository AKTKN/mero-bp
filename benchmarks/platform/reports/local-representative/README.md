# Representative installed smoke reports

Review state **AWAITING_USER_REVIEW**

All reports use 10,000 paired physical shots at p = 0.0008, with fixed budgets
and one installed sample set per family. These are the representative points
from the prepared 36-point grid. The full grid's expected total is 360,000
physical shots and 1,840,000 decoder rows.

| Family | Point | Physical shots | Decoder rows | Figure and counts |
| --- | --- | ---: | ---: | --- |
| Rotated surface | d5, 5 rounds | 10,000 | 60,000 | [PDF](surface/smoke.pdf) · [Counts](surface/summary.csv) |
| Superdense color | d3, 3 rounds | 10,000 | 50,000 | [PDF](color/smoke.pdf) · [Counts](color/summary.csv) |
| Gong bivariate bicycle | BB72, 6 rounds | 10,000 | 40,000 | [PDF](bb/smoke.pdf) · [Counts](bb/summary.csv) · [Per-observable counts](bb/observables.csv) |
| Total | | 30,000 | 150,000 | |

The installed smoke used simulator `43a0a1bac012b1cbf9b44e3e84b71cb1b9e9c1c7`,
catalog `06f02b22915da8e59ae7ab961a602fe740096f6f`, and the accepted MERO
native wheel. The three reports were independently recounted from committed
data. Checks covered coverage, paired truth, shared matrix hashes, metadata
roles and interval normalization. The PDF and PNG files were rendered and
inspected, and each replotted byte for byte from its compact summary.
All original raw datasets remain in the workspace artifact area.

To regenerate a figure from this directory using the installed report
dependencies and TeX, give the report an output directory that contains the
compact summary.

```sh
python ../../report.py --plot-only --output surface
```
