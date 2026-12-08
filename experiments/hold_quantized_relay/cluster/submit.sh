#!/usr/bin/env bash
# Run from the dedicated stage directory on the PBS login host.
set -euo pipefail
stage=$(pwd -P)
jobscript="$stage/source/experiments/hold_quantized_relay/cluster/job.pbs"
submissions="$stage/state/submissions"
pbs=/opt/pbs/bin
[[ -r "$stage/SOURCE_SHA" && -r "$jobscript" ]]
mkdir -p -- "$submissions" "$stage/logs"
exec 9>"$submissions/.submit.lock"
flock -n 9

submit() {
    local key=$1 name=$2 resources=$3 wall=$4 vars=$5 receipt active id
    shift 5
    receipt="$submissions/$key.jobid"
    if [[ -s "$receipt" ]]; then
        cat "$receipt"
        return
    fi
    active=$("$pbs/qselect" -u "$(id -un)" -N "$name")
    [[ -z $active ]] || { printf '%s already active: %s\n' "$name" "$active" >&2; return 2; }
    id=$("$pbs/qsub" -N "$name" -l "$resources,walltime=$wall" -v "$vars" \
        -o "$stage/logs/" "$@" "$jobscript")
    [[ $id =~ ^[0-9]+(\.[a-zA-Z0-9_.-]+)?$ ]]
    printf '%s\n' "$id" > "$receipt.pending"
    mv -- "$receipt.pending" "$receipt"
    printf 'id=%s\nresources=%s\nwall=%s\nvariables=%s\nsource=%s\noutput=%s\ndependency_options=%s\n' \
        "$id" "$resources" "$wall" "$vars" "$(<"$stage/SOURCE_SHA")" "$stage/logs/$id" "$*" >"$submissions/$key.txt"
    printf '%s\n' "$id"
}

retry_failed() {
    local key=$1 job status
    [[ -s "$submissions/$key.jobid" ]] || return 0
    job=$(<"$submissions/$key.jobid")
    status=$("$pbs/qstat" -xf "$job" | awk '/^    (job_state|Exit_status) = / {print $3}')
    [[ $(sed -n '1p' <<< "$status") == F && $(sed -n '2p' <<< "$status") =~ ^-?[0-9]+$ &&
       $(sed -n '2p' <<< "$status") != 0 ]] || {
        printf '%s is not a confirmed failed job. Check qstat -xf %s\n' "$key" "$job" >&2; return 2
    }
    mv -- "$submissions/$key.jobid" "$submissions/$key.$job.jobid"
    mv -- "$submissions/$key.txt" "$submissions/$key.$job.txt"
}

production_rank() {
    local family=$1 rank=$2 nodes=$3
    shift 3
    submit "$family-rank$rank" "hqr-${family,,}-r$rank" 'select=1:ncpus=96:mem=256gb' 24:00:00 \
        "HQR_ACTION=production,HQR_FAMILY=$family,HQR_RANK=$rank,HQR_NODES=$nodes" "$@"
}

analysis_job() {
    local family=$1 nodes=$2 rank dependency
    local ids=()
    for ((rank=0; rank<nodes; rank++)); do
        ids+=("$(<"$submissions/$family-rank$rank.jobid")")
    done
    dependency=$(IFS=:; printf '%s' "${ids[*]}")
    submit "$family-analysis" "hqr-${family,,}-summary" 'select=1:ncpus=1:mem=16gb' 06:00:00 \
        "HQR_ACTION=analysis,HQR_FAMILY=$family" -W "depend=afterok:$dependency"
}

case ${1:-} in
    pilot|retry-pilot)
        [[ ${1} != retry-pilot ]] || retry_failed pilot
        submit pilot hqr-pilot 'select=1:ncpus=4:mem=16gb' 00:50:00 'HQR_ACTION=pilot'
        ;;
    production)
        family=${2:?Specify A or B}
        nodes=${3:?Specify 1 to 3 nodes}
        [[ $family == A || $family == B ]]
        [[ $nodes =~ ^[123]$ && -s "$stage/state/pilot-validation.json" ]]
        after=()
        if [[ -n ${4:-} ]]; then
            [[ $4 =~ ^[0-9]+(\.[a-zA-Z0-9_.-]+)?$ ]]
            after=(-W "depend=afterok:$4")
        fi
        if [[ -s "$submissions/$family-nodes" ]]; then
            [[ $(<"$submissions/$family-nodes") == "$nodes" ]]
        else
            printf '%s\n' "$nodes" >"$submissions/$family-nodes"
        fi
        for ((rank=0; rank<nodes; rank++)); do
            id=$(production_rank "$family" "$rank" "$nodes" "${after[@]}")
            printf '%s-rank%s %s\n' "$family" "$rank" "$id"
        done
        id=$(analysis_job "$family" "$nodes")
        printf '%s-analysis %s\n' "$family" "$id"
        ;;
    resume-rank)
        family=${2:?Specify A or B}
        rank=${3:?Specify the failed rank}
        [[ $family == A || $family == B ]]
        nodes=$(<"$submissions/$family-nodes")
        [[ $rank =~ ^[012]$ && $rank -lt $nodes ]]
        retry_failed "$family-rank$rank"
        production_rank "$family" "$rank" "$nodes"
        ;;
    retry-analysis)
        family=${2:?Specify A or B}
        [[ $family == A || $family == B ]]
        retry_failed "$family-analysis"
        analysis_job "$family" "$(<"$submissions/$family-nodes")"
        ;;
    *) printf 'Usage: submit.sh pilot|retry-pilot|production FAMILY NODES [AFTEROK_JOB]|resume-rank A|B RANK|retry-analysis A|B\n' >&2; exit 2 ;;
esac
