#!/usr/bin/env bash
# stdout is reserved for the ready private venv path.
set -euo pipefail

die() { printf 'sliding-window runtime: %s\n' "$*" >&2; exit 2; }

[[ $# == 1 && -n ${PBS_JOBID:-} && -n ${PBS_O_WORKDIR:-} &&
   -r ${PBS_NODEFILE:-} ]] || die 'Usage inside a PBS allocation: prepare_runtime.sh STAGE_DIR'
stage=$(cd -- "$1" && pwd -P)
[[ $stage == "$(cd -- "$PBS_O_WORKDIR" && pwd -P)" ]] ||
    die 'The staged study must be the PBS submission directory'
cd -- "$stage"
qec_exec=${QEC_EXEC:-$HOME/containers/qec-decoder/bin/qec-exec}
shared=${QEC_SHARED_VENV:-$HOME/containers/qec-decoder/venv}
image=${QEC_IMAGE:-$HOME/containers/qec-decoder/python312-trixie.sif}
apptainer=${QEC_APPTAINER:-$HOME/.local/apptainer/bin/apptainer}
[[ $shared == /* && -f $shared/pyvenv.cfg && -x $qec_exec &&
   -r $image && -x $apptainer ]] || die 'Missing a path in the installed shared runtime'
shared=$(cd -- "$shared" && pwd -P)
"$qec_exec" --check-pbs 1 1 >&2

wheelhouse="$stage/wheelhouse"
sums="$wheelhouse/SHA256SUMS"
[[ -f $sums && ! -L $sums ]] || die "Missing regular checksum list at $sums"
declare -A pinned=()
wheels=()
while read -r hash file extra; do
    file=${file#\*}
    [[ $hash =~ ^[0-9a-fA-F]{64}$ && $file =~ ^[a-zA-Z0-9_.+-]+\.whl$ &&
       -z $extra && -z ${pinned["$file"]:-} &&
       -f $wheelhouse/$file && ! -L $wheelhouse/$file ]] ||
        die 'Invalid, duplicate, missing or linked wheel in SHA256SUMS'
    pinned["$file"]=1
    wheels+=("$wheelhouse/$file")
done < "$sums"
(( ${#wheels[@]} > 0 )) || die 'Empty wheelhouse'
for file in "$wheelhouse"/*.whl; do
    [[ -n ${pinned["${file##*/}"]:-} ]] || die "Unpinned wheel: $file"
done
(cd -- "$wheelhouse" && sha256sum --strict --check SHA256SUMS >&2)

runtime="$stage/runtime"
[[ ! -L $runtime ]] || die 'Runtime directory must not be a symbolic link'
mkdir -p -- "$runtime"
exec 8>"$runtime/.prepare.lock"
flock -n 8 || die 'Another process is preparing the staged runtime'

shared_site=$(QEC_VENV="$shared" "$qec_exec" python -I -B -c \
    'import sysconfig; print(sysconfig.get_path("purelib"))')
[[ $shared_site == "$shared/"* && -d $shared_site ]] ||
    die 'Container did not resolve the shared venv site-packages'
fingerprint=$( {
    sha256sum -- "$sums"
    printf '%s\n' "$shared_site"
    stat -Lc '%n %s %y' -- "$image"
} | sha256sum )
fingerprint=${fingerprint%% *}
receipt="$runtime/venv-$fingerprint.path"

verify_private() {
    QEC_VENV="$private" "$qec_exec" python -I -B - "$private" <<'PY' >&2
from importlib import import_module
from pathlib import Path
import sys

expected = Path(sys.argv[1]).resolve()
if Path(sys.prefix).resolve() != expected:
    raise SystemExit(f"Unexpected private Python prefix {sys.prefix}")
module = import_module("mero_bp_sliding_ablation._sliding_native")
if not Path(module.__file__).resolve().is_relative_to(expected):
    raise SystemExit(f"Staged sliding native module was not installed privately: {module.__file__}")
print(f"Private native module: {module.__file__}")
PY
}

if [[ -f $receipt ]]; then
    read -r private < "$receipt"
    suffix=${private#"$runtime/venv-$fingerprint."}
    [[ $suffix =~ ^[a-zA-Z0-9]{8}$ && -f $private/pyvenv.cfg &&
       -f $private/.ready && ! -L $private && $(< "$private/.ready") == "$fingerprint" ]] ||
        die "Invalid private runtime receipt $receipt"
    verify_private
    printf 'Reusing the private venv %s\n' "$private" >&2
else
    private=$(mktemp -d "$runtime/venv-$fingerprint.XXXXXXXX")
    printf 'Provisioning the private venv %s\n' "$private" >&2
    QEC_VENV="$shared" "$qec_exec" python -I -B -m venv --without-pip "$private" >&2
    private_site=$(QEC_VENV="$private" "$qec_exec" python -I -B -c \
        'import sysconfig; print(sysconfig.get_path("purelib"))')
    [[ $private_site == "$private/"* && -d $private_site ]] ||
        die 'Container did not resolve the private venv site-packages'
    printf '%s\n' "$shared_site" > "$private_site/shared-site-packages.pth"
    QEC_VENV="$private" "$qec_exec" python -I -B -m pip --isolated --disable-pip-version-check \
        --require-virtualenv --no-cache-dir install --prefix "$private" --no-index \
        --no-deps --ignore-installed --no-compile "${wheels[@]}" >&2
    verify_private
    printf '%s\n' "$fingerprint" > "$private/.ready"
    tmp=$(mktemp "$runtime/.venv-path.XXXXXXXX")
    printf '%s\n' "$private" > "$tmp"
    mv -- "$tmp" "$receipt"
fi
printf '%s\n' "$private"
