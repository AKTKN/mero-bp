# Completed workstation smoke points

Review state **AWAITING_USER_REVIEW**

The three reports use only completed 10,000-shot points. The paired decoder
cases share each point's physical sample set. Independently recounted
observables, exact binomial intervals, decoder metadata, and resource
observations are available beside each figure.

| Family | Completed points | Valid physical shots | Verified decoder rows | Report |
| --- | ---: | ---: | ---: | --- |
| Rotated surface | 11 of 12 | 110,000 | 660,000 | [PDF](surface/smoke.pdf) · [Counts](surface/summary.csv) |
| Superdense color | 10 of 16 | 100,000 | 500,000 | [PDF](color/smoke.pdf) · [Counts](color/summary.csv) |
| Gong bivariate bicycle | 3 of 8 | 30,000 | 120,000 | [PDF](bb/smoke.pdf) · [Counts](bb/summary.csv) · [Per-observable counts](bb/observables.csv) |
| Total | 24 of 36 | 240,000 | 1,280,000 | |

The workstation runs were stopped cleanly to preserve resumable prefixes.
Surface d9 at p = 0.003 reached 1,792 shots, color d7 at p = 0.002 reached
2,048 shots, and BB72 at p = 0.003 reached 3,584 shots. Those prefixes and
their 35,328 decoder rows are recorded in the local inventory and raw stores.
The other nine incomplete points are prepared. The bundle carries the full
36-point grid for the PBS workflow. [Point and sample inventory](inventory.json)

The run used the installed simulator from
`43a0a1bac012b1cbf9b44e3e84b71cb1b9e9c1c7` and the catalog from
`06f02b22915da8e59ae7ab961a602fe740096f6f`. The final simulator wheel
reopened the original stores and computed the remaining case budgets.
The local raw stores and portable campaign locks are retained separately
from tracked reports. The installed reader, independent recount, and
byte-identical rsmf replot all passed.

Replot from the compact summary in a family directory using the installed
report dependencies and TeX.

```sh
python ../../report.py --plot-only --output surface
```
