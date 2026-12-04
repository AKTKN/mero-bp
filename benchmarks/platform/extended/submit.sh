#!/bin/sh
set -eu
umask 077
scripts=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
. "$scripts/prepare_site.sh"
[ "$#" -eq 2 ] || [ "$#" -eq 3 ] ||
    fail "Usage: $0 SITE prepare|pilot|verify-pilot|resume|fresh|verify [ATTEMPT]"
[ -z "${PBS_JOBID:-}" ] || fail "Submit from the login node"
load_site "$1"
stage=$2
attempt=${3:-1}
case "$attempt" in
    0*|*[!0-9]*) fail "ATTEMPT must be a positive integer" ;;
esac

case "$stage" in
    prepare) target="$scripts/prepare_compute.sh" ;;
    verify-pilot|verify)
        check_ready
        target="$scripts/verify_compute.sh"
        ;;
    pilot|resume|fresh)
        check_ready
        set -- "$QEC_RUN/jobs/$stage/"*.pbs
        [ "$#" -eq 1 ] && [ -f "$1" ] ||
            fail "Expected one compiled PBS script for $stage"
        target=$1
        ;;
    *) fail "Unknown stage: $stage" ;;
esac
if [ "$stage" = resume ]; then
    [ -f "$QEC_RUN/verification/prefix.json" ] || fail "The verify-pilot job must finish before resume"
fi

shell_quote() {
    printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

submissions="$QEC_RUN/submissions/$stage"
claim="$submissions/attempt-$attempt"
mkdir -p -- "$submissions"
signature=$(mktemp "$submissions/.submission.XXXXXX")
trap 'rm -f -- "$signature"' EXIT
sha256sum -- "$site" "$target" "$scripts/prepare_site.sh" >"$signature"
if [ "$stage" != prepare ]; then
    sha256sum -- "$QEC_RUN/ready.sha256" >>"$signature"
fi
if ! mkdir -- "$claim" 2>/dev/null; then
    [ -f "$claim/signature.sha256" ] || fail "Submission is pending for $stage attempt $attempt"
    cmp -s -- "$signature" "$claim/signature.sha256" ||
        fail "Stale submission receipt: $claim"
    [ -f "$claim/job_id" ] ||
        fail "Submission outcome is unknown. Check the scheduler and $claim before retrying."
    cat -- "$claim/job_id"
    exit 0
fi
cp -- "$signature" "$claim/signature.sha256"

set -- -o "$claim/scheduler.out" -e "$claim/scheduler.err"
case "$stage" in
    prepare|verify-pilot|verify)
        wrapper="$claim/$stage.pbs"
        {
            printf '#!/bin/sh\nset -eu\n'
            printf 'sha256sum --check --status '
            shell_quote "$claim/signature.sha256"
            printf '\n'
            printf 'exec /bin/sh '
            shell_quote "$target"
            printf ' '
            shell_quote "$site"
            if [ "$stage" != prepare ]; then
                printf ' %s' "$stage"
            fi
            printf '\n'
        } >"$wrapper"
        cpus=1
        [ "$stage" != prepare ] || cpus=$QEC_PREP_CPUS
        set -- "$@" -N "qec-$stage" -l "select=1:ncpus=$cpus:mem=$QEC_PBS_MEMORY" \
            -l "walltime=$QEC_PBS_WALLTIME"
        if [ -n "${QEC_PBS_QUEUE:-}" ]; then
            set -- "$@" -q "$QEC_PBS_QUEUE"
        fi
        target=$wrapper
        ;;
esac
printf '%s\n' qsub "$@" "$target" >"$claim/qsub.argv"
if ! qsub "$@" "$target" >"$claim/qsub.out" 2>"$claim/qsub.err"; then
    cat -- "$claim/qsub.err" >&2
    fail "qsub failed. Check the scheduler and $claim before retrying."
fi
job_id=$(cat -- "$claim/qsub.out")
case "$job_id" in
    ''|*[!A-Za-z0-9_.-]*) fail "Unrecognized qsub response: $claim/qsub.out" ;;
esac
printf '%s\n' "$job_id" | grep -Eq '^[0-9]+(\.[A-Za-z0-9_.-]+)?$' ||
    fail "Unrecognized qsub job ID: $claim/qsub.out"
printf '%s\n' "$job_id" >"$claim/.job_id"
mv -- "$claim/.job_id" "$claim/job_id"
printf '%s\n' "$job_id"
