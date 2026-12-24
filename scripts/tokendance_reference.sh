#!/usr/bin/env bash
set -euo pipefail
umask 077

die() {
    printf '%s\n' "$*" >&2
    exit 1
}

if [[ $# -lt 2 || $# -gt 3 || "$2" != /* ]]; then
    printf 'Usage: %s {cpu|prepare-a5000|run-a5000|prepare-h100|run-h100} ABSOLUTE_WORK_DIR [--generative-agents]\n' "$0" >&2
    exit 2
fi
if [[ $# == 3 && ( "$1" != run-a5000 || "$3" != --generative-agents ) ]]; then
    die 'Use --generative-agents only with run-a5000.'
fi
case "$1" in
    cpu|prepare-a5000|run-a5000|prepare-h100|run-h100) action="$1" ;;
    *) die "Choose cpu, prepare-a5000, run-a5000, prepare-h100, or run-h100." ;;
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

source_root="$work/sources"
if [[ "$action" == cpu ]]; then
    python="$(command -v python3)"
    "$python" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Use Python 3.10 or newer.")'
else
    [[ "$(uname -s):$(uname -m)" == Linux:x86_64 ]] ||
        die "The CUDA runtime requires Linux x86_64."
    hardware="${action#*-}"
    runtime="$work/$hardware"
    command -v flock >/dev/null
    exec 9>"$work/.$hardware.lock"
    flock -n 9 || die "Another $hardware operation holds the lock for $work."
    if [[ "$hardware" == a5000 ]]; then
        source_root="$runtime/sources"
    fi
fi

bash "$project/scripts/tokendance_sources.sh" stage "$source_root"
knlp="$source_root/knlp"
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

if [[ "$hardware" == h100 ]]; then
    : "${CUDA_HOME:?Set CUDA_HOME to the pinned CUDA 13.0 toolkit}"
    read -r expected_image model_revision <<< "$(python3 -c '
import json, sys
pins = json.load(open(sys.argv[1]))
print(pins["current_cuda"]["image"], pins["model_revision"])
' "$inputs/profile.json")"
    model_dir="/scratch/hf/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/$model_revision"
    [[ "${KMESH_IMAGE_DIGEST:-}" == "$expected_image" ]] ||
        die "Launch the pinned OCI image and set KMESH_IMAGE_DIGEST to $expected_image."
    cuda_arch=9.0
    source_pair=current
else
    unset KMESH_IMAGE_DIGEST KMESH_TARGET_VOLUME
    export CUDA_HOME="$runtime/toolkit/nvidia/cu13"
    wheel_cuda_include="$runtime/venv/lib/python3.13/site-packages/nvidia/cu13/include"
    export CPATH="$CUDA_HOME/include/cccl:$CUDA_HOME/include:$wheel_cuda_include${CPATH:+:$CPATH}"
    cuda_arch=8.6
    source_pair=a5000
    model_dir="$runtime/model"
fi
python="$runtime/venv/bin/python"
profile_id="$(git hash-object "$inputs/profile.json")"
export HF_HOME="$work/cache/huggingface"
export UV_CACHE_DIR="$work/cache/uv" UV_PYTHON_INSTALL_DIR="$work/python"
export UV_LINK_MODE=copy

check_toolkit() {
    [[ -x "$CUDA_HOME/bin/nvcc" && "$("$CUDA_HOME/bin/nvcc" --version)" == *'release 13.0,'* ]] ||
        die "CUDA_HOME must point to the CUDA 13.0 toolkit."
    if [[ "$hardware" == a5000 ]]; then
        [[ -x "$CUDA_HOME/bin/ptxas" && -x "$CUDA_HOME/nvvm/bin/cicc" &&
           -f "$CUDA_HOME/include/cuda_runtime.h" && -f "$CUDA_HOME/lib/libcudart.so" ]] ||
            die "The private CUDA toolkit is missing its compiler tools or development files."
    fi
}

if [[ "$action" == prepare-* ]]; then
    command -v uv >/dev/null || die "uv is required to prepare the CUDA runtime."
    command -v c++ >/dev/null || die "A C++ compiler is required to build LMCache."
    mkdir -p -- "$runtime" "$runtime/build-tmp"
    rm -f -- "$runtime/ready"
    export TMPDIR="$runtime/build-tmp"
    if [[ ! -x "$python" ]]; then
        uv venv --python 3.13.15 "$runtime/venv"
    fi
    "$python" -c 'import sys; sys.exit(0 if sys.version_info[:3] == (3, 13, 15) else "Expected Python 3.13.15 in the virtual environment.")'

    if [[ "$hardware" == a5000 && ! -e "$runtime/toolkit" ]]; then
        staged_toolkit="$(mktemp -d "$runtime/.toolkit.XXXXXX")"
        trap 'rm -rf -- "$staged_toolkit"' EXIT
        uv pip install --python "$python" --target "$staged_toolkit" --only-binary :all: \
            'cuda-toolkit[nvcc,cccl]==13.0.3'
        lib="$staged_toolkit/nvidia/cu13/lib"
        if [[ ! -e "$lib/libcudart.so" ]]; then
            test -f "$lib/libcudart.so.13"
            ln -s libcudart.so.13 "$lib/libcudart.so"
        fi
        mv -- "$staged_toolkit" "$runtime/toolkit"
        trap - EXIT
    fi
    check_toolkit
    uv pip install --python "$python" -r "$inputs/requirements-cuda.lock" \
        --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match

    export PATH="$CUDA_HOME/bin:$runtime/venv/bin:$PATH"
    if [[ "$hardware" == a5000 ]]; then
        "$python" "$project/scripts/tokendance_a5000.py" probe > "$runtime/device.json"
    else
        export CPATH="$runtime/venv/lib/python3.13/site-packages/nvidia/cu13/include${CPATH:+:$CPATH}"
    fi
    build_log="$(mktemp "$work/results/$hardware-build.XXXXXX")"
    printf 'LMCache build log %s\n' "$build_log"
    (
        cd "$source_root/lmcache"
        TORCH_CUDA_ARCH_LIST="$cuda_arch" MAX_JOBS="${MAX_JOBS:-4}" NVCC_THREADS="${NVCC_THREADS:-1}" \
            SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 "$python" setup.py build_ext --inplace
    ) 2>&1 | tee "$build_log"

    "$python" - "$inputs" "$source_root/vllm" "$model_dir" <<'PY'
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
    printf '%s reference runtime ready at %s\n' "$hardware" "$runtime"
    exit 0
fi

[[ -x "$python" && -s "$runtime/ready" && "$(cat "$runtime/ready")" == "$profile_id" ]] ||
    die "Run prepare-$hardware in $work before starting this profile."
check_toolkit
export PATH="$CUDA_HOME/bin:$runtime/venv/bin:$PATH"
export TOKENDANCE_MODE=cuda TOKENDANCE_SOURCE_PAIR="$source_pair"
export TOKENDANCE_VLLM_SOURCE="$source_root/vllm" TOKENDANCE_LMCACHE_SOURCE="$source_root/lmcache"
export TOKENDANCE_MODEL_DIR="$model_dir"
TOKENDANCE_WHEEL_PACKAGE="$("$python" -c 'from pathlib import Path; import sysconfig; print(Path(sysconfig.get_paths()["purelib"]) / "vllm")')"
export TOKENDANCE_WHEEL_PACKAGE
attempt_prefix="$hardware"
workload_args=()
if [[ $# == 3 ]]; then
    attempt_prefix=a5000-generative-agents
    workload_args=(--workload "$project/workloads/tokendance-generative-agents")
fi
attempt="$(mktemp -d "$work/results/$attempt_prefix.XXXXXX")"
printf '%s reference results %s\n' "$attempt_prefix" "$attempt"
export TOKENDANCE_OUTPUT="$attempt/capture"
git -C "$project" rev-parse HEAD > "$attempt/evidencestore-commit.txt"
if [[ "$hardware" == a5000 ]]; then
    "$python" "$project/scripts/tokendance_a5000.py" derive \
        "$inputs" "$project/scripts/tokendance_a5000.patch" "$attempt/harness" "$runtime/device.json" \
        "${workload_args[@]}"
    inputs="$attempt/harness"
fi
make -C "$knlp" --no-print-directory -j1 -f Makefile.tokendance \
    TOKENDANCE_DIR="$inputs" TOKENDANCE_PY="$python" TOKENDANCE_CONFIG=defconfigs/tokendance-cuda tokendance-plan > "$attempt/plan.json"
make -C "$knlp" --no-print-directory -j1 -f Makefile.tokendance \
    TOKENDANCE_DIR="$inputs" TOKENDANCE_PY="$python" TOKENDANCE_CONFIG=defconfigs/tokendance-cuda tokendance-gpu
(
    cd "$attempt/capture"
    sha256sum -c SHA256SUMS
    test -s report.json
    test -s codec/codec.json
)
printf '%s reference passed. Results %s\n' "$attempt_prefix" "$attempt/capture"
