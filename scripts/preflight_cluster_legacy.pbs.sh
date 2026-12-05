#!/usr/bin/env bash
#PBS -N mero-legacy
#PBS -l select=1:ncpus=8:mem=8gb
#PBS -j oe

set -euo pipefail
cd "${PBS_O_WORKDIR:?submit from the MERO-BP repository root}"
ulimit -s unlimited
QEC_EXEC="${QEC_EXEC:-$HOME/containers/qec-decoder/bin/qec-exec}"
"$QEC_EXEC" --check-pbs 8 8

: "${CONFIG_FILE:?set CONFIG_FILE to a legacy experiment or replica YAML}"
exec "$QEC_EXEC" python -I -m qec_decoder_sim.benchmark preflight "$CONFIG_FILE"
