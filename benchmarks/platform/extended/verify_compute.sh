#!/bin/sh
set -eu
umask 077
scripts=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
. "$scripts/prepare_site.sh"
[ "$#" -eq 2 ] || fail "Usage: $0 SITE verify-pilot|verify"
[ -n "${PBS_JOBID:-}" ] || fail "Use submit.sh SITE $2 from the login node"
case "$2" in
    verify-pilot|verify) ;;
    *) fail "Unknown verification stage: $2" ;;
esac
load_site "$1"
check_ready
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1
exec "$QEC_ENVIRONMENT/bin/python" -I "$scripts/configure_site.py" "$2" "$QEC_RUN"
