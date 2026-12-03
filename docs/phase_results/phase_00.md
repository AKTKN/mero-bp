# Phase 0 — Environment and contracts

- `python scripts/validate_setup.py` passed, including five fixture SHA-256 checks and two NPZ CRC checks. The Conda interpreter's `python scripts/validate_setup.py --with-simulator` also passed and parsed all six native YAMLs.
- The independent source audit verified 202 installed package files against the exact simulator main pin, ran 61 upstream contract tests, prepared 22 bounded point/view models and exercised rsmf → RevTeX PDF → PNG. [Source audit](../source_audit/implementation_contract_check.md)
- The existing Conda environment was missing the required CMake/Ninja and Python build tools. Installed the four wheels, froze versions and recorded standalone build commands. [Environment](../environment.md)
- `git init -b main` initialized the extracted MERO-BP folder without replacing existing files. `git remote -v` returned no entries. PUSH_BLOCKED pending the intended MERO-BP remote and branch. Phase work continues locally.
