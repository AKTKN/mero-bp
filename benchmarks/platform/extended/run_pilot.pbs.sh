#!/usr/bin/env bash
#PBS -N mero-package-pilot
#PBS -l select=1:ncpus=2:mem=4gb
#PBS -l walltime=00:30:00
#PBS -j oe

set -euo pipefail
cd "${PBS_O_WORKDIR:?submit from the MERO-BP repository root}"
ulimit -s unlimited
QEC_EXEC="${QEC_EXEC:-$HOME/containers/qec-decoder/bin/qec-exec}"
"$QEC_EXEC" --check-pbs 2 4

pilot=${PILOT:-bb72}
case "$pilot" in
    bb72|bb144) ;;
    *) printf 'Expected PILOT=bb72 or PILOT=bb144, got %s\n' "$pilot" >&2; exit 2 ;;
esac
campaigns="benchmarks/platform/extended"
campaign="$campaigns/campaign_${pilot}_stock_pilot.v4.yaml"
runtime="${RUNTIME_FILE:-$campaigns/runtime.package-first.$pilot.apptainer.local.yaml}"
work="work/apptainer-pilots/$pilot/${PBS_JOBID:?PBS job ID is required}"
inputs=("$campaign")
if [[ $pilot == bb144 ]]; then
    # The measured combined roster is too large for 4 GiB. Keep all cases
    # and sample identities, and admit the heavier view in its own process.
    "$QEC_EXEC" python -I "$campaigns/split_bb144_pilot.py" "$campaign" "$work"
    inputs=("$work/tesseract-xyz.yaml" "$work/other-cases.yaml")
fi

for input in "${inputs[@]}"; do
    lock="$work/benchmark.lock.json"
    if [[ $pilot == bb144 ]]; then
        name=${input##*/}
        lock="$work/${name%.yaml}/benchmark.lock.json"
    fi
    "$QEC_EXEC" qec-benchmark prepare "$input" --output "$lock" --offline
    "$QEC_EXEC" qec-benchmark preflight --lock "$lock" --runtime "$runtime"
    if [[ ${PREFLIGHT_ONLY:-0} != 1 ]]; then
        if [[ $input == "${inputs[-1]}" ]]; then
            exec "$QEC_EXEC" qec-benchmark run --lock "$lock" --runtime "$runtime"
        fi
        "$QEC_EXEC" qec-benchmark run --lock "$lock" --runtime "$runtime"
    fi
done
