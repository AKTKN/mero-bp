# Source and conformance provenance

The selected MERO-BP algorithm is the user's fixed HIST VONLY-NODE V1/H-X/S61. Only that model's update specification and small data-only conformance assets are carried into this package. Historical experimental implementations, alternative decoders, dense trajectories and narrative reports are not runtime dependencies.

The source supplied for numerical inspection was `VONLY_NODE_reproduction.zip`, SHA-256 `827be74a6dc61469aa7f083d9bf40e7c349c964a9c733b8bf67d9ab24b2f48c9`. Its ordered portable C++ source and frozen original kernel were compiled for fixture validation. `tests/fixtures/provenance.json` records source-entry hashes, compiler flags, environment, selected shot identities and actual comparison results. The setup ships the resulting data, not those multi-model source files or architecture-specific binaries.

Five selected BB144 shots cover iteration counts 7, 860, 6140, 34 and 18060. For those cases, the source audit matched stored endpoints, full final correction bitstrings and binary64 final marginals using both the portable and original kernels. Six hand-derived complete tiny cases were also replayed in the source audit. These checks validate the reference data, not a new MERO package implementation. Phase 3/4 must run the newly written engine against them.

The user selected merged `main` in `AKTKN/qec-decoder-sim` on 2026-12-04. `configs/upstream_lock.json` freezes commit ab548e71034f02f7458d0dd035e20768a6c8b319. `docs/source_audit/source_inventory.json` lists inspected source paths, URLs and hashes. Current main API/configuration checks and cluster memory/storage probes are recorded beside it. The previous code-family audit is retained unchanged under `docs/source_audit/historical_code_family/` and is explicitly historical. Numerical fixture provenance and the fixed MERO model are unchanged.

The original PriorTilt paper and official repository are cited in `algorithm.md` and `references.bib`. The offset portion is implemented from the stated mathematical rule. This setup contains no copied PriorTilt runtime. Preserve attribution in future documentation and retain original notices if later explicitly adding third-party source.

The setup authors verified fixture integrity, JSON/TOML configuration, native smoke configuration parsing and strict circuit/DEM preparation. Production C++/Python implementation, unit tests of that future implementation, real MERO smoke decoding and final figure rendering remain scheduled phases. See `setup_validation.md` for the actual checks performed on this delivered kit.
