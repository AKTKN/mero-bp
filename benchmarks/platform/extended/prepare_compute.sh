#!/bin/sh
set -eu
umask 077
scripts=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
. "$scripts/prepare_site.sh"
[ "$#" -eq 1 ] || fail "Usage: $0 SITE"
[ -n "${PBS_JOBID:-}" ] || fail "Use submit.sh SITE prepare from the login node"
load_site "$1"

unset PYTHONPATH
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1

mkdir -p -- "$QEC_RUN"
exec 9>"$QEC_RUN/prepare.guard"
flock -n 9 || fail "Preparation is already running: $QEC_RUN"
if [ -f "$QEC_RUN/ready.sha256" ]; then
    check_ready
    printf '%s\n' "Prepared files verified: $QEC_RUN/ready.sha256"
    exit 0
fi

tool="$QEC_BUNDLE/scripts/platform_wheelhouse.py"
campaign="$QEC_BUNDLE/configs/campaign_bb72_extended_pilot.v4.yaml"
source_lock="$QEC_BUNDLE/inputs/bb72/lock.json"
installation="$QEC_RUN/installed.json"
python="$QEC_ENVIRONMENT/bin/python"
prepared="$QEC_RUN/prepared/benchmark.lock.json"
mkdir -p -- "$QEC_RUN/configs" "$QEC_RUN/jobs"
hashes=$(mktemp "$QEC_RUN/.prepare.XXXXXX")
trap 'rm -f -- "$hashes"' EXIT
sha256sum -- "$site" "$tool" "$campaign" "$source_lock" \
    "$QEC_BUNDLE/receipts/wheels.json" "$QEC_BUNDLE/requirements.txt" >"$hashes"
if [ -f "$QEC_RUN/preparation.sha256" ]; then
    cmp -s -- "$hashes" "$QEC_RUN/preparation.sha256" ||
        fail "Site or staged inputs changed. Use a new run directory."
else
    cp -- "$hashes" "$QEC_RUN/preparation.sha256"
fi

"$QEC_BOOTSTRAP_PYTHON" -I "$tool" install "$QEC_BUNDLE" "$QEC_ENVIRONMENT"
"$python" -I "$tool" record "$QEC_BUNDLE" "$installation" >"$QEC_RUN/installed-modules.json"
"$python" -I "$scripts/configure_site.py" render "$campaign" "$source_lock" "$QEC_RUN" \
    "$python" "$installation" "${QEC_SCRATCH:-}" "$QEC_PILOT_CPUS" "$QEC_RESUME_CPUS" \
    "$QEC_PBS_MEMORY" "$QEC_PBS_WALLTIME" "${QEC_PBS_QUEUE:-}"

benchmark() {
    "$python" -I -m qec_decoder_sim.benchmark "$@"
}

if [ ! -f "$prepared" ]; then
    benchmark prepare "$QEC_RUN/configs/campaign.yaml" --output "$prepared" --offline
fi
sha256sum -- "$prepared" "$installation" "$scripts/configure_site.py" "$scripts/verify_compute.sh" \
    "$scripts/prepare_site.sh" "$scripts/submit.sh" >>"$hashes"
for stage in pilot resume fresh; do
    runtime="$QEC_RUN/configs/runtime.$stage.yaml"
    benchmark preflight --lock "$prepared" --runtime "$runtime" >"$QEC_RUN/preflight.$stage.json"
    shots=128
    attempt=1
    [ "$stage" != pilot ] || shots=64
    [ "$stage" != resume ] || attempt=2
    jobs="$QEC_RUN/jobs/$stage"
    benchmark submit --lock "$prepared" --runtime "$runtime" --output "$jobs" \
        --max-shots "$shots" --attempt "$attempt" --dry-run
    set -- "$jobs/"*.pbs
    [ "$#" -eq 1 ] && [ -f "$1" ] || fail "Expected one compiled PBS script in $jobs"
    sha256sum -- "$runtime" "$1" "$jobs/job-plan.json" >>"$hashes"
done
sha256sum --check --status "$hashes" || fail "Prepared files changed during setup"
mv -- "$hashes" "$QEC_RUN/ready.sha256"
printf '%s\n' "Prepared files verified: $QEC_RUN/ready.sha256"
