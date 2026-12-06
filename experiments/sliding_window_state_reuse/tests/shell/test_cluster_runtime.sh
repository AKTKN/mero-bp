#!/usr/bin/env bash
# Isolated qec-exec simulator: no scheduler, Apptainer or pip invocation.
set -euo pipefail

unset SW_CPUS SW_WORKERS SW_MEMORY_GIB SW_MICROBATCH SW_MAIN_SHOTS SW_WALLTIME_SECONDS
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
fixture=$(mktemp -d)
trap 'rm -rf -- "$fixture"' EXIT
stage="$fixture/stage"
nested="$stage/repo/experiments/sliding_window_state_reuse/cluster"
mkdir -p -- "$nested" "$stage/inbox" "$stage/wheelhouse" "$fixture/shared/site-packages"
cp -- "$root/cluster/prepare_runtime.sh" "$nested/"
cp -- "$root/cluster/runtime.conf" "$stage/"
touch -- "$nested/driver.py" "$stage/inbox/stage_manifest.json" "$stage/inbox/checkpoint.tar" \
    "$fixture/image.sif" "$fixture/shared/pyvenv.cfg" "$fixture/nodefile"
wheel="$stage/wheelhouse/mero_bp_sliding_ablation-0.1.0-cp312-cp312-linux_x86_64.whl"
printf 'staged wheel bytes\n' > "$wheel"
(cd -- "$stage/wheelhouse" && sha256sum "${wheel##*/}" > SHA256SUMS)
export QEC_EXEC="$fixture/qec-exec" QEC_APPTAINER=/bin/true QEC_IMAGE="$fixture/image.sif"
export QEC_SHARED_VENV="$fixture/shared" MOCK_LOG="$fixture/exec.log"

cat > "$QEC_EXEC" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$MOCK_LOG"
if [[ ${1:-} == '--check-pbs' ]]; then
    (( ${MOCK_CPUS:-96} >= $2 && ${MOCK_GIB:-256} >= $3 )) || exit 2
    exit 0
fi
if [[ $1 == --pbs-allocation ]]; then
    if [[ -n ${MOCK_DELAY_SECONDS:-} ]]; then sleep "$MOCK_DELAY_SECONDS"; fi
    printf '%s %s\n' "${MOCK_CPUS:-96}" "$((${MOCK_GIB:-256} * 1024**3))"
    exit 0
fi
[[ $1 == python && $2 == -I && $3 == -B ]]
shift 3
case $1 in
    -c)
        printf '%s/site-packages\n' "$QEC_VENV"
        ;;
    -m)
        if [[ $2 == venv ]]; then
            [[ $3 == --without-pip && $QEC_VENV == "$QEC_SHARED_VENV" && $4 == "$PBS_O_WORKDIR/runtime/"* ]]
            mkdir -p "$4/site-packages"
            touch -- "$4/pyvenv.cfg"
        else
            [[ $2 == pip && $QEC_VENV == "$PBS_O_WORKDIR/runtime/"* ]]
            [[ " $* " == *" --prefix $QEC_VENV --no-index --no-deps --ignore-installed --no-compile "* ]]
            [[ $(< "$QEC_VENV/site-packages/shared-site-packages.pth") == "$QEC_SHARED_VENV/site-packages" ]]
            touch -- "$QEC_VENV/private-installed"
            printf 'mock private wheel installed\n'
        fi
        ;;
    -)
        [[ -f $QEC_VENV/private-installed && $2 == "$QEC_VENV" ]]
        cat >/dev/null
        ;;
    *)
        [[ -f $QEC_VENV/private-installed && $1 == "$PBS_O_WORKDIR/repo/experiments/sliding_window_state_reuse/cluster/driver.py" ]]
        [[ " $* " == *' --cpus 96 --workers 95 --memory-gib 192 --allocation-cpus 96 --allocation-bytes 274877906944 '* ]]
        [[ " $* " == *" --main-shots ${SW_MAIN_SHOTS:-2000000} "* ]]
        [[ "${*: -2}" == '--mode preflight' ]]
        remaining=${*: -3:1}
        if [[ -n ${SW_WALLTIME_SECONDS:-} ]]; then
            (( remaining > 0 && remaining <= SW_WALLTIME_SECONDS ))
        else
            [[ $remaining == 0 ]]
        fi
        printf 'MOCK_DRIVER_OK\n'
        ;;
esac
MOCK
chmod +x "$QEC_EXEC"

pbs="$root/cluster/run_sliding_window.pbs"
prepare="$root/cluster/prepare_runtime.sh"
for script in "$pbs" "$prepare" "$root/cluster/runtime.conf"; do bash -n "$script"; done
grep -Fxq '#PBS -l select=1:ncpus=96:mem=256gb' "$pbs"
if grep -q '^#PBS.*walltime' "$pbs"; then exit 1; fi
printf 'PASS: 96 slots and 256 GiB with no explicit PBS walltime\n'
if env -u PBS_JOBID -u PBS_O_WORKDIR -u PBS_NODEFILE bash "$pbs" >"$fixture/failed.log" 2>&1; then
    exit 1
fi
[[ ! -e $stage/runtime && ! -e $MOCK_LOG ]]
printf 'PASS: no allocation refuses before touching runtime\n'

export PBS_JOBID=42.mock PBS_O_WORKDIR="$stage" PBS_NODEFILE="$fixture/nodefile" SLIDING_MODE=preflight
if MOCK_CPUS=95 bash "$pbs" >"$fixture/failed.log" 2>&1; then exit 1; fi
if MOCK_GIB=191 bash "$pbs" >"$fixture/failed.log" 2>&1; then exit 1; fi
[[ ! -e $stage/runtime ]]
printf 'PASS: inadequate allocation refuses before private setup\n'
if SW_WORKERS=96 bash "$pbs" >"$fixture/failed.log" 2>&1; then exit 1; fi
[[ ! -e $stage/runtime ]]
printf 'PASS: reserve one coordinator CPU slot\n'
if SW_MAIN_SHOTS=199999 bash "$pbs" >"$fixture/failed.log" 2>&1; then exit 1; fi
if SW_MAIN_SHOTS=2000001 bash "$pbs" >"$fixture/failed.log" 2>&1; then exit 1; fi
if SW_WALLTIME_SECONDS=0 bash "$pbs" >"$fixture/failed.log" 2>&1; then exit 1; fi
[[ ! -e $stage/runtime ]]
printf 'PASS: invalid shot target and explicit nonpositive limit refused\n'

bash "$pbs" >"$fixture/first.log" 2>&1
SW_MAIN_SHOTS=200000 SW_WALLTIME_SECONDS=86400 bash "$pbs" >"$fixture/second.log" 2>&1
grep -q '^MOCK_DRIVER_OK$' "$fixture/first.log"
grep -q '^MOCK_DRIVER_OK$' "$fixture/second.log"
[[ $(grep -c '^python -I -B -m pip ' "$MOCK_LOG") == 1 && ! -e $stage/outputs ]]
grep -q 'Reusing the private venv' "$fixture/second.log"
printf 'PASS: default unlimited application time and 2,000,000 shots, finite smoke override and private reuse\n'
if SW_WALLTIME_SECONDS=1 MOCK_DELAY_SECONDS=2 bash "$pbs" >"$fixture/failed.log" 2>&1; then exit 1; fi
grep -q 'Runtime preparation exhausted the job budget' "$fixture/failed.log"
printf 'PASS: finite override accounts for setup time\n'

printf 'unverified changes\n' >> "$wheel"
if bash "$pbs" >"$fixture/failed.log" 2>&1; then exit 1; fi
[[ $(grep -c '^python -I -B -m pip ' "$MOCK_LOG") == 1 ]]
grep -q 'FAILED' "$fixture/failed.log"
printf 'PASS: wheel checksum mismatch precludes runtime reuse\n'

mv -- "$wheel" "$wheel.modified"
printf 'staged wheel bytes\n' > "$wheel"
touch -- "$stage/wheelhouse/extra.whl"
if bash "$pbs" >"$fixture/failed.log" 2>&1; then exit 1; fi
grep -q 'Unpinned wheel' "$fixture/failed.log"
printf 'PASS: unlisted wheel refused\n'
