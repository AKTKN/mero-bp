#!/usr/bin/env bash
# Run from the dedicated stage directory on the PBS login host.
set -euo pipefail
stage=$(pwd -P)
experiment="$stage/source/experiments/adaptive_local_bp"
jobs="$stage/state/submissions"
pbs=/opt/pbs/bin
[[ -r "$stage/SOURCE_SHA" && -r "$experiment/cluster/job.pbs" ]]
mkdir -p -- "$jobs" "$stage/logs"
exec 9>"$jobs/.submit.lock"
flock -n 9

submit() {
    local key=$1 name=$2 resources=$3 wall=$4 vars=$5 receipt active id record
    shift 5
    receipt="$jobs/$key.jobid"
    if [[ -s "$receipt" ]]; then
        cat "$receipt"
        return
    fi
    active=$("$pbs/qselect" -u "$(id -un)" -N "$name")
    [[ -z $active ]] || { printf '%s already active: %s\n' "$name" "$active" >&2; return 2; }
    id=$("$pbs/qsub" -N "$name" -l "$resources,walltime=$wall" -v "$vars" \
        -o "$stage/logs/" "$@" "$experiment/cluster/job.pbs")
    [[ $id =~ ^[0-9]+(\.[a-zA-Z0-9_.-]+)?$ ]]
    printf '%s\n' "$id" > "$receipt.pending"
    mv -- "$receipt.pending" "$receipt"
    record="$jobs/$key.txt"
    printf 'id=%s\nresources=%s\nwall=%s\nvariables=%s\nsource=%s\noutput=%s\n' \
        "$id" "$resources" "$wall" "$vars" "$(<"$stage/SOURCE_SHA")" "$stage/logs/$id" >"$record"
    printf '%s\n' "$id"
}

retry_failed() {
    local key=$1 receipt job status
    receipt="$jobs/$key.jobid"
    [[ -s "$receipt" ]] || return 0
    job=$(<"$receipt")
    status=$("$pbs/qstat" -xf "$job" | awk '/^    (job_state|Exit_status) = / {print $3}')
    [[ $(sed -n '1p' <<< "$status") == F && $(sed -n '2p' <<< "$status") =~ ^-?[0-9]+$ &&
       $(sed -n '2p' <<< "$status") != 0 ]] || {
        printf '%s is not a confirmed failed job. Check qstat -xf %s\n' "$key" "$job" >&2
        return 2
    }
    mv -- "$receipt" "$jobs/$key.$job.jobid"
    mv -- "$jobs/$key.txt" "$jobs/$key.$job.txt"
}

case ${1:-} in
    pilot|retry-pilot)
        [[ ${1} != retry-pilot ]] || retry_failed pilot
        submit pilot alb144-pilot 'select=1:ncpus=4:mem=16gb' 00:35:00 'ALBP_ACTION=pilot'
        ;;
    production)
        nodes=${2:?Specify between 1 and 3 nodes}
        [[ $nodes =~ ^[123]$ && -s "$stage/state/pilot-validation.json" ]]
        if [[ -s "$jobs/nodes" ]]; then
            [[ $(<"$jobs/nodes") == "$nodes" ]]
        else
            printf '%s\n' "$nodes" > "$jobs/nodes"
        fi
        ids=()
        for ((rank=0; rank<nodes; rank++)); do
            id=$(submit "rank$rank" "alb144-r$rank" 'select=1:ncpus=96:mem=256gb' 24:00:00 \
                "ALBP_ACTION=production,ALBP_RANK=$rank,ALBP_NODES=$nodes")
            ids+=("$id")
            printf 'rank%s %s\n' "$rank" "$id"
        done
        dependency=$(IFS=:; printf '%s' "${ids[*]}")
        id=$(submit analysis alb144-analysis 'select=1:ncpus=1:mem=16gb' 03:00:00 \
            'ALBP_ACTION=analysis' -W "depend=afterok:$dependency")
        printf 'analysis %s\n' "$id"
        ;;
    resume-rank)
        rank=${2:?Specify the failed rank}
        nodes=$(<"$jobs/nodes")
        [[ $rank =~ ^[012]$ && $rank -lt $nodes ]]
        retry_failed "rank$rank"
        submit "rank$rank" "alb144-r$rank" 'select=1:ncpus=96:mem=256gb' 24:00:00 \
            "ALBP_ACTION=production,ALBP_RANK=$rank,ALBP_NODES=$nodes"
        ;;
    retry-analysis)
        retry_failed analysis
        ids=()
        for ((rank=0; rank<$(<"$jobs/nodes"); rank++)); do
            ids+=("$(<"$jobs/rank$rank.jobid")")
        done
        dependency=$(IFS=:; printf '%s' "${ids[*]}")
        submit analysis alb144-analysis 'select=1:ncpus=1:mem=16gb' 03:00:00 \
            'ALBP_ACTION=analysis' -W "depend=afterok:$dependency"
        ;;
    *) printf 'Usage: submit.sh pilot|retry-pilot|production NODES|resume-rank RANK|retry-analysis\n' >&2; exit 2 ;;
esac
