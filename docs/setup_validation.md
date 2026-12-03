# Setup validation: merged main and cluster design

Inspection date: 2026-12-04. This record concerns setup specifications, native infrastructure audit, configuration utilities and unchanged reference assets. A newly implemented MERO core, actual MERO preflight/runs, cluster measurements and figures remain implementation phases.

## Preserved numerical references and scaffold

The selected algorithm, arithmetic order, defaults and fixture bytes are unchanged. The previous setup checked both ordered scalar and frozen AVX512 reference kernels against five historical endpoints/correction bits/final binary64 marginals, plus six tiny complete cases. These are original-reference checks, not tests of a new MERO implementation. Fixture provenance remains unchanged.

The original 2026-12-03 build-scaffold audit is preserved in source_audit/build_scaffold_audit.json. CMake presets and a private non-decoder probe exercised configuration/build/CTest/wheel/import plumbing. The probe is not shipped. No new C++ numerical success is claimed. The production CMake guard still rejects a missing core.

## Main source and infrastructure

Current source is main@ab548e71034f02f7458d0dd035e20768a6c8b319. Source hashes and branch migration are recorded under source_audit. Previous evidence is unchanged under historical_code_family and does not define current APIs.

Actual native tests were run in three bounded scopes: contract/config/model/DEM/sampling (61 passed), resource/sampling/PBS/spawned-fixture workers (18 passed, 3 deselected), and storage/codec/PBS (19 passed, 1 deselected). The selections overlap; they are not a claimed total of distinct tests. Exclusions require optional comparison-decoder dependencies. Native fixture workers are not MERO. Commands/limitations are retained in the audit records.

The real native store probe used 1,024 K=12 synthetic rows and a 65,536-byte writer budget; peak estimated buffered bytes were 63,552. It exercised publication/reopen validation, streamed row checking, compaction, duplicate/conflicting retries, locking, scratch cleanup and failures on either side of the manifest boundary. See storage_probe_results.json and storage_audit.md.

## Configurations and setup utilities

All four original smoke YAMLs were parsed under actual main; seven highest-p standard-provider view models were strictly prepared and converted. Two new one-point cluster templates were also parsed and prepared. Surface d5 z_only has H(72,301), E=566, K=1; BB72 z_only has H(252,2592), E=8856, K=12. This validates config/providers/DEM, not an absent MERO factory. No production simulation or figure campaign was launched.

Setup utility tests check exact native result/writer formulas, memory/writer/disk rejection, separate uncompressed writer and measured compressed disk widths, resident scaling, unmeasured status, invalid types/ranges, deterministic seed domain, bounded partial replicas/continuation, existing-output rejection, duplicate YAML/unknown-key rejection and index overflow. Independent reviews identified and resolved writer-fit, repeated-replica, and compressed-width issues. Exact final commands/counts appear in source_audit/setup_tools_validation.json.

`scripts/validate_setup.py --with-simulator` parses all six YAMLs and checks JSON/TOML/Python syntax, fixed defaults, main pin and protected fixtures. `--verify-delivery` checks every delivered file before edits. The final validation result is stored in source_audit/delivery_validation.json.

## Delivery boundary

The ZIP has one relative mero-bp/ root, a SHA256 manifest and CRC-checked members. It excludes Git internals, environments, native binaries, build outputs, audit run stores and trajectories. A clean extraction is validated before delivery. Fresh-project runtime phases remain NOT_STARTED; existing implementations use UPGRADE_PROMPT without replacing actual status.
