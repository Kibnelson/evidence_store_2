#!/usr/bin/env bash
set -euo pipefail
umask 077

die() {
    printf '%s\n' "$*" >&2
    exit 1
}

if [[ $# != 2 || "$2" != /* ]]; then
    printf 'Usage: %s {cpu|prepare-h100|run-h100} ABSOLUTE_WORK_DIR\n' "$0" >&2
    exit 2
fi
case "$1" in
    cpu|prepare-h100|run-h100) action="$1" ;;
    *) die "Choose cpu, prepare-h100, or run-h100." ;;
esac

unset PYTHONHOME PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
work="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$2")"
case "$work" in
    /|"$project"|"$project"/*) die "Use a work directory outside the EvidenceStore checkout." ;;
esac

unset TOKENDANCE_MODE TOKENDANCE_VLLM_SOURCE TOKENDANCE_LMCACHE_SOURCE \
    TOKENDANCE_OUTPUT TOKENDANCE_RUNTIME_VOLUME TOKENDANCE_MODEL_DIR TOKENDANCE_DOCKER \
    TOKENDANCE_BUNDLE TOKENDANCE_SOURCE_PAIR TOKENDANCE_VERIFICATION TOKENDANCE_WHEEL_PACKAGE
mkdir -p -- "$work"

if [[ "$action" == cpu ]]; then
    python="$(command -v python3)"
    "$python" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Use Python 3.10 or newer.")'
else
    [[ "$(uname -s):$(uname -m)" == Linux:x86_64 ]] ||
        die "The H100 reference runtime requires Linux x86_64."
    command -v flock >/dev/null
    exec 9>"$work/.h100.lock"
    flock -n 9 || die "Another H100 operation holds the lock for $work."
fi

bash "$project/scripts/tokendance_sources.sh" stage "$work/sources"
knlp="$work/sources/knlp"
inputs="$knlp/tools/reproduce/tokendance"
mkdir -p -- "$work/results"

if [[ "$action" == cpu ]]; then
    attempt="$(mktemp -d "$work/results/cpu.XXXXXX")"
    printf 'CPU reference results %s\n' "$attempt"
    TOKENDANCE_SOURCE_PAIR=current TOKENDANCE_OUTPUT="$attempt/capture" \
        make -C "$knlp" --no-print-directory -j1 -f Makefile.tokendance \
            TOKENDANCE_PY="$python" TOKENDANCE_CONFIG=defconfigs/tokendance-cpu tokendance-plan > "$attempt/plan.json"
    TOKENDANCE_SOURCE_PAIR=current TOKENDANCE_OUTPUT="$attempt/capture" \
        make -C "$knlp" --no-print-directory -j1 -f Makefile.tokendance \
            TOKENDANCE_PY="$python" TOKENDANCE_CONFIG=defconfigs/tokendance-cpu tokendance-cpu
    TMPDIR="$attempt" make -C "$knlp" --no-print-directory -j1 -f Makefile.tokendance \
        TOKENDANCE_PY="$python" tokendance-test
    test -s "$attempt/capture/result.json"
    printf 'CPU reference passed. Results %s\n' "$attempt/capture"
    exit 0
fi

: "${CUDA_HOME:?Set CUDA_HOME to the pinned CUDA 13.0 toolkit}"
export PATH="$CUDA_HOME/bin:$PATH"
[[ "$("$CUDA_HOME/bin/nvcc" --version)" == *'release 13.0,'* ]] ||
    die "CUDA_HOME must point to the CUDA 13.0 toolkit."
expected_image="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["current_cuda"]["image"])' "$inputs/profile.json")"
[[ "${KMESH_IMAGE_DIGEST:-}" == "$expected_image" ]] ||
    die "Launch the pinned OCI image and set KMESH_IMAGE_DIGEST to $expected_image."

runtime="$work/h100"
python="$runtime/venv/bin/python"
profile_id="$(git hash-object "$inputs/profile.json")"
export HF_HOME="$work/cache/huggingface"
export UV_CACHE_DIR="$work/cache/uv" UV_PYTHON_INSTALL_DIR="$work/python"
export UV_LINK_MODE=copy

if [[ "$action" == prepare-h100 ]]; then
    command -v uv >/dev/null || die "uv is required to prepare the pinned H100 runtime."
    command -v c++ >/dev/null || die "A C++ compiler is required to build LMCache."
    mkdir -p -- "$runtime" "$work/build-tmp"
    rm -f -- "$runtime/ready"
    export TMPDIR="$work/build-tmp"
    if [[ ! -x "$python" ]]; then
        uv venv --python 3.13.15 "$runtime/venv"
    fi
    "$python" -c 'import sys; sys.exit(0 if sys.version_info[:3] == (3, 13, 15) else "Expected Python 3.13.15 in the H100 virtual environment.")'
    uv pip install --python "$python" -r "$inputs/requirements-cuda.lock" \
        --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match

    export PATH="$runtime/venv/bin:$PATH"
    export CPATH="$runtime/venv/lib/python3.13/site-packages/nvidia/cu13/include${CPATH:+:$CPATH}"
    (
        cd "$work/sources/lmcache"
        TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS="${MAX_JOBS:-4}" NVCC_THREADS="${NVCC_THREADS:-1}" \
            SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 "$python" setup.py build_ext --inplace
    )

    "$python" - "$inputs" "$work/sources/vllm" "$runtime/model" <<'PY'
from pathlib import Path
import sys
import sysconfig

from huggingface_hub import snapshot_download

inputs, vllm, model = map(Path, sys.argv[1:])
sys.path.insert(0, str(inputs))
from contract import cuda_profile, digest, profile, validate_model

wheel = Path(sysconfig.get_paths()["purelib"]) / "vllm"
for name, expected in cuda_profile()["extension_hashes"].items():
    extensions = sorted(wheel.glob(f"{name}.*.so"))
    if len(extensions) != 1 or digest(extensions[0]) != expected:
        raise SystemExit(f"The installed vLLM wheel extension differs from the pin: {name}")
for binary in wheel.rglob("*.so"):
    destination = vllm / "vllm" / binary.relative_to(wheel)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() and destination.resolve() == binary.resolve():
        continue
    destination.symlink_to(binary)

try:
    validate_model(model)
except ValueError:
    pins = profile()
    snapshot_download(
        "Qwen/Qwen2.5-0.5B-Instruct",
        revision=pins["model_revision"],
        allow_patterns=list(pins["model_files"]),
        local_dir=str(model),
    )
    validate_model(model)
PY
    printf '%s\n' "$profile_id" > "$runtime/ready"
    printf 'H100 reference runtime ready at %s\n' "$runtime"
    exit 0
fi

[[ -x "$python" && -s "$runtime/ready" && "$(cat "$runtime/ready")" == "$profile_id" ]] ||
    die "Prepare the pinned H100 runtime in $work before running it."
export PATH="$runtime/venv/bin:$PATH"
export TOKENDANCE_MODE=cuda TOKENDANCE_SOURCE_PAIR=current
export TOKENDANCE_VLLM_SOURCE="$work/sources/vllm" TOKENDANCE_LMCACHE_SOURCE="$work/sources/lmcache"
export TOKENDANCE_MODEL_DIR="$runtime/model"
TOKENDANCE_WHEEL_PACKAGE="$("$python" -c 'from pathlib import Path; import sysconfig; print(Path(sysconfig.get_paths()["purelib"]) / "vllm")')"
export TOKENDANCE_WHEEL_PACKAGE
attempt="$(mktemp -d "$work/results/h100.XXXXXX")"
printf 'H100 reference results %s\n' "$attempt"
export TOKENDANCE_OUTPUT="$attempt/capture"
make -C "$knlp" --no-print-directory -j1 -f Makefile.tokendance \
    TOKENDANCE_PY="$python" TOKENDANCE_CONFIG=defconfigs/tokendance-cuda tokendance-plan > "$attempt/plan.json"
make -C "$knlp" --no-print-directory -j1 -f Makefile.tokendance \
    TOKENDANCE_PY="$python" TOKENDANCE_CONFIG=defconfigs/tokendance-cuda tokendance-gpu
(
    cd "$attempt/capture"
    sha256sum -c SHA256SUMS
    test -s report.json
    test -s codec/codec.json
)
printf 'H100 reference passed. Results %s\n' "$attempt/capture"
