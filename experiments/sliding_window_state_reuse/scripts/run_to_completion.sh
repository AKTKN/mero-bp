#!/usr/bin/env bash
# Follow the frozen paired stages with a verified report and reproducibility bundle.
set -Eeuo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
study_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$study_dir"
mkdir -p outputs
exec 9>outputs/.pipeline.lock
flock -n 9
stage=initializing
record_status() {
    printf '%s\t%s\n' "$(date -Is)" "$1" > outputs/.pipeline_status.tmp
    mv -f outputs/.pipeline_status.tmp outputs/pipeline_status.txt
}
trap 'code=$?; if test "$code" -ne 0; then record_status "$stage interrupted or failed (exit $code)"; fi' EXIT

stage=main
record_status "$stage running"
python -m mero_bp_sliding_ablation.cli run main --cpus 8 --workers 8 --microbatch 32
stage=diagnostics
record_status "$stage running"
python -m mero_bp_sliding_ablation.cli run diagnostics --cpus 8 --workers 8 --microbatch 32
stage=analysis
record_status "$stage running"
export PYTHONPATH="$study_dir/src"
python -m mero_bp_sliding_ablation.analysis outputs --output outputs/report
unset PYTHONPATH
stage=archive
record_status "$stage running"
python -m mero_bp_sliding_ablation.cli archive
record_status "complete"
