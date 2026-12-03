# Streaming evaluation and smoke figures

`python -m mero_bp.benchmark.analyze RUN ...` uses the pinned native lazy reader and the native endpoint mismatch counts. It processes one committed batch at a time, adding Python integer shot, error, convergence, per-observable and iteration statistics. Both converged and unconverged rows contribute to the endpoint denominator. Native summaries and generation are checked against the streamed results. Duplicate run paths, sample/case coverage and campaign replica indices are rejected before pooling those rows.

The analyzer recognizes the standard rotated surface and Gong BB72 Z-memory configurations. Surface data use the parity transform, and BB72 data use block survival across all twelve observables. Both transform two-sided exact 95% Clopper–Pearson bounds. Zero-error points use the transformed upper bound with a limit glyph.

The output JSON includes compact sufficient counts, native sample and case identities, physical settings, model and artifact hashes, and run generations. A CSV holds the point-level aggregates. Ragged all-shot arrays do not enter the analyzer. `--plot-only` uses saved JSON and calls rsmf and pdftocairo. See [normalization and rendering](../smoke_and_evaluation.md).
