# PriorTilt paper benchmark status

State **READY_FOR_USER_REVIEW**

| Gate | Status | Evidence |
|---|---|---|
| Exact paper parameters and native behavior | Passed | [Parameter and engine audit](PAPER_AUDIT.md) |
| 26 pinned circuits and strict lossless matrix equality | Passed | [Catalog and matrix audit](catalog/README.md) |
| 13 configurations and 104 cases, offline preparation and relocation | Passed | [Resolved point and case identities](provenance/resolved_points.json) |
| Clean offline wheel install | Passed | [Versions and binary fingerprints](provenance/deployment.json) |
| Representative native pilot and exact continuation | Passed | [Independent scoring and 16-to-32 check](VALIDATION.md) |
| 256 shots on each of 26 points and independent recount | Passed | [26,624 verified rows and local resource projection](VALIDATION.md) |
| Rsmf figures and compact reproducible data | Passed | [Paper LER](reports/local_256/paper_ler.pdf) · [Failure union](reports/local_256/failure_union_per_cycle.pdf) · [Checksums](reports/local_256/SHA256SUMS) |
| PBS wrapper and rendered preparation rehearsal | Passed with mocked PBS | [Validation evidence](VALIDATION.md) |
| PBS compute-node resource and filesystem profile | Pending first site pilot | [PBS deployment](PBS_NOTES.md) |

The 28 benchmark tests, 20 core Python tests, six Release CTests and six
ASan/UBSan CTests passed. The local samples and execution logs are under
the ignored `runs/priortilt_paper/validation` directory.

The production target per basis is 1,000,000 shots. Production shots and
PBS submissions are both zero. The first site action is the two-basis
BB144 p=0.003 pilot with 256 shots per basis and compute-node profiling.
[Site configuration and launch](PBS_NOTES.md)
