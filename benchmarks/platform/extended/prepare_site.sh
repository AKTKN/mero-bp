# Shared shell validation for the PBS login and compute entry points.
fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

load_site() {
    [ -f "$1" ] || fail "Missing site file: $1"
    site=$(realpath -- "$1")
    # This is the caller's shell configuration, sourced on login and compute nodes.
    . "$site"

    for path in "${QEC_BUNDLE:?}" "${QEC_BOOTSTRAP_PYTHON:?}" \
        "${QEC_ENVIRONMENT:?}" "${QEC_RUN:?}" "${QEC_SCRATCH:-/}"; do
        case "$path" in
            /*) ;;
            *) fail "Site paths must be absolute: $path" ;;
        esac
        [ "$(printf '%s' "$path" | wc -l)" -eq 0 ] || fail "Site paths must occupy one line"
    done
    QEC_BUNDLE=$(realpath -m -- "$QEC_BUNDLE")
    QEC_ENVIRONMENT=$(realpath -m -- "$QEC_ENVIRONMENT")
    QEC_RUN=$(realpath -m -- "$QEC_RUN")
    case "$QEC_ENVIRONMENT/" in
        "$QEC_BUNDLE/"*|"$QEC_RUN/"*) fail "Use a separate environment prefix" ;;
    esac
    case "$QEC_RUN/" in
        "$QEC_BUNDLE/"*|"$QEC_ENVIRONMENT/"*) fail "Use a separate durable run directory" ;;
    esac
    if [ -n "${QEC_SCRATCH:-}" ]; then
        QEC_SCRATCH=$(realpath -m -- "$QEC_SCRATCH")
    fi
    for cpus in "${QEC_PREP_CPUS:?}" "${QEC_PILOT_CPUS:?}" "${QEC_RESUME_CPUS:?}"; do
        case "$cpus" in
            0*|*[!0-9]*) fail "CPU counts must be positive integers" ;;
        esac
    done
    [ "$QEC_PILOT_CPUS" -ne "$QEC_RESUME_CPUS" ] || fail "Use different pilot and resume CPU counts"
    [ "$QEC_PREP_CPUS" -ge "$QEC_PILOT_CPUS" ] && [ "$QEC_PREP_CPUS" -ge "$QEC_RESUME_CPUS" ] ||
        fail "The prepare allocation must accommodate both CPU profiles for preflight"
    printf '%s\n' "${QEC_PBS_MEMORY:?}" | grep -Eq '^[1-9][0-9]*[kKmMgGtT][bB]$' ||
        fail "Set QEC_PBS_MEMORY to a PBS size such as 4gb"
    printf '%s\n' "${QEC_PBS_WALLTIME:?}" | grep -Eq '^[0-9]+:[0-5][0-9]:[0-5][0-9]$' ||
        fail "Set QEC_PBS_WALLTIME to HH:MM:SS"
    case "${QEC_PBS_QUEUE:-}" in
        *[!a-zA-Z0-9_.-]*) fail "Use a PBS queue name containing letters, digits, _, . or -" ;;
    esac
}

check_ready() {
    [ -f "$QEC_RUN/ready.sha256" ] || fail "The prepare job must finish before this stage"
    sha256sum --check --status "$QEC_RUN/ready.sha256" ||
        fail "Prepared files changed. Restore the recorded files or prepare a new run directory."
}
