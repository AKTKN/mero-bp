# MERO-BP versus the PriorTilt paper decoders

This campaign compares the released MERO-BP defaults with the paper's tuned
three-phase PriorTilt, Relay-BP-1 and upstream width-32 BeamSearch. It tests
whether MERO's frozen settings transfer to the three paper codes. Each
schema-4 YAML has two physical points, one per memory basis, and four cases
per point. The independent sample stream at each point is shared across
the four cases by absolute shot ID.

| Code | Code parameters | Cycles | CNOT error rates | Detectors / observables / merged mechanisms |
|---|---|---:|---|---:|
| [BB144](configs/bb144) | `[[144,12,12]]` | 12 | 0.001, 0.002, 0.003, 0.004, 0.005 | 936 / 12 / 8784 |
| [BB70](configs/bb70) | `[[70,6,9]]` | 9 | 0.0005, 0.0008, 0.001, 0.002 | 350 / 6 / 3850 |
| [GB102](configs/gb102) | `[[102,22,9]]` | 9 | 0.0005, 0.0008, 0.001, 0.002 | 510 / 22 / 6528 |

BB144 uses Bravyi uniform circuit-level noise. BB70 and GB102 use the
published moving-qubit circuit-level noise with loss and leakage excluded.
The `xyz` view retains every detector and observable of the delivered
single-basis experiment. The simulator matrices match the ordered author
matrices and float64 priors exactly on all 26 points. The physical rate
`p` comes from the source circuit. [Paper](https://arxiv.org/abs/2611.13373v1) ·
[Author manifest](https://github.com/ionq-publications/PriorTiltDecoder/blob/8eefd37d694b5942fe60ec6d5c82ce97f3d2a450/StimCircuit/manifest.json) ·
[Catalog provenance and matrix audit](catalog/README.md)

| Case | Preset | Maximum configured work |
|---|---|---|
| `mero` | V1/H-X/S61 with its released global-shot seed | 18,060 iterations |
| `priortilt` | Full-precision schedule by code and rate | 60 ordinary iterations plus 3,000 rounds of six |
| `relay` | Table I gamma distribution and the F64 Relay-BP-1 variant | 80 initial iterations plus 300 legs of 60 |
| `beamsearch` | Upstream `beam32_340iters`, one result | 340 sweeps along a branch at width 32 |

The release roster lists every config and original artifact fingerprint.
The setup audit covers the CSV settings, native phase boundaries, seed
policies and limits. The prepared lock records requested and fully resolved
parameters, per-point effective seeds and native implementation identities.
[Roster](experiment_manifest.json) · [Parameter fixture](paper_parameters.json) · [Paper and native audit](PAPER_AUDIT.md)

## Plan from the repository root

```bash
paper=benchmarks/platform/priortilt_paper
bash "$paper/scripts/campaign.sh" plan --code bb144 --p 0.003
bash "$paper/scripts/campaign.sh" plan --all
```

The full roster has 13 YAMLs, 26 point jobs and 104 decoder cases. The
fixed target is 1,000,000 shots per basis, for 26 million physical shots
and 104 million decoder rows overall. A BB144 `p=0.003` plan shows two
four-case point jobs at the shared BB144 dataset root with per-rate work
and attempt paths. Its example allocation is two CPUs and 4 GiB per job.
The PBS guide covers site configuration, queue and runtime overrides,
portable inputs, the 256-shot pilot, scheduler receipts and continuation.
[PBS deployment and first-pilot commands](PBS_NOTES.md)

## Reproduce preparation and bounded validation

Use the pinned package-first environment and stage the author artifacts on
a permitted host. The catalog guide gives the exact `build_snapshot.py` and
`stage.py` commands. Keep the downloaded circuit bytes and portable bundles
in ignored storage with the author license. The verified wheel and source
revisions are recorded in the validation evidence. [Input acquisition](catalog/README.md) ·
[Install requirements](runtime/requirements.offline.txt) · [Validation evidence](VALIDATION.md)

```bash
paper=benchmarks/platform/priortilt_paper
inputs="$PWD/runs/priortilt_paper/inputs"
local_work="$PWD/runs/priortilt_paper/local-validation"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
python "$paper/scripts/generate.py" --check
python "$paper/scripts/validate.py" --work "$local_work" \
  --cache "$inputs/catalog-cache" --portable "$inputs/portable" \
  --matrix-audit "$inputs/matrix_audit.json" --report "$local_work/resolved_points.json"
python "$paper/scripts/pilot.py" --prepared "$local_work" \
  --output "$local_work/pilot" --code bb144 --p 0.003 --shots 32
python -m pytest -q "$paper"
```

`validate.py` prepares and preflights both input routes and compares the
resolved identities and ordered matrix hashes. The local pilot accepts up
to 256 shots per point and creates a separate dataset for each code. To
validate all of a code's rates, omit `--p` and use a fresh pilot directory.
The PBS workflow uses its own per-code durable dataset and one exclusive
writer per physical point. Keep the same code root, lock and compatible
engines when increasing `--max-shots` for an accepted prefix. Change only
the completion target and operational allocation for that continuation.

## Analyze committed data

```bash
python "$paper/scripts/analyze.py" \
  --dataset "bb144=$local_work/pilot/bb144" --lock-root "$local_work/bb144" \
  --output "$local_work/report" --label 'Local validation pilot' --plot --failure-plot
```

Add `--dataset bb70=…` and `--dataset gb102=…` for other code roots and
supply their prepared locks. `--reference` takes the pinned PriorTilt
checkout and overlays the authors' published curves as dashed references.
Render PDFs with the installed rsmf, LaTeX and `pdftocairo`. Use
`--from-summary` with the same plot flags to render again without opening
the datasets. For large reports run on a compute allocation with disk-backed
`--scratch`. The paired join stages up to 16 bytes per shot of the common
prefix for one GB102 point, with 4,096-row reads and no retained corrections,
syndromes or marginals.

For each basis the report counts decoded shots `N`, observable-block
mismatches `M`, invalid corrections `U`, valid corrections with a logical
mismatch `W`, correct valid corrections `C`, and their failure union
`F = U + W`. Missing diagnostic roles remain null. The primary statistic
is `(M_X / N_X + M_Z / N_Z) / cycles`. The separate failure statistic
replaces `M` with `F`. Native nonlinear survival rates remain available in
their own fields. The two-basis sum uses simultaneous 95% bounds from
97.5% per-basis Clopper–Pearson intervals. Zero-event estimates use upper
limits on log plots. Matched risk differences use the two discordant
probabilities on the four-case common prefix, with Bonferroni exact
intervals and an exact McNemar p-value. Work statistics use the native
declared counters. BeamSearch work and comparable single-shot latency are
unavailable from the stored rows.

The million-shot target is a fixed-budget screen. The authors' published
denominators range into hundreds of millions of shots and beyond. Read
low-rate results with their denominators and intervals before deciding
whether further shots are justified. The PBS pilot measures the site
allocation and durable I/O before any production launch.

The completed local pilot covers all 26 points, with 256 shots per basis
and 26,624 verified decoder rows. The setup is ready for user review.
[Benchmark status](STATUS.md) · [Pilot figure](reports/local_256/paper_ler.pdf) ·
[Failure-union figure](reports/local_256/failure_union_per_cycle.pdf) ·
[Pilot counts and resource evidence](VALIDATION.md)
