#!/usr/bin/env bash
set -euo pipefail

scripts=$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec "${QEC_PAPER_PLANNER_PYTHON:-python3}" -I -B "$scripts/workflow.py" "$@"
