#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 2 ]]; then
  printf 'Usage: %s JOB_DIR COMMON_DIR\n' "$0" >&2
  exit 2
fi
: "${SLURM_JOB_ID:?Run inside the GPU allocation}"
IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:?Missing Slurm GPU assignment}"
worker_count="${#gpus[@]}"
if [[ "$worker_count" != 1 && "$worker_count" != 4 ]]; then
  printf 'Allocate one GPU for the smoke or four GPUs for the replica run.\n' >&2
  exit 2
fi
host="$(hostname -s)"
case "$host" in
  gpu-grad-01|gpu-teach-01) ;;
  *) printf 'Run in a GPU allocation. Found %s.\n' "$host" >&2; exit 1 ;;
esac
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
driver_major="${driver%%.*}"
if ! [[ "$driver_major" =~ ^[0-9]+$ ]] || (( driver_major < 580 )); then
  printf 'CUDA 13.2 requires NVIDIA driver branch 580 or newer. Found %s on %s.\n' "$driver" "$host" >&2
  exit 1
fi

root="$(cd "$1" && pwd -P)"
common="$(cd "$2" && pwd -P)"
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ "$source_dir" != "$root/source" ]]; then
  printf 'Run the build from the job checkout at %s/source.\n' "$root" >&2
  exit 1
fi
deployment="$(cat "$source_dir/deployment")"
if [[ "$deployment" != colocated_blend ]]; then
  printf 'Build from the colocated CacheBlend branch checkout.\n' >&2
  exit 2
fi
exec 9>"$root/.smoke.lock"
flock -n 9
commit="$(git -C "$source_dir" rev-parse HEAD)"
if [[ -f "$root/runtime-ready" ]]; then
  if [[ "$(cat "$root/runtime-ready")" == "$commit" && -x "$root/venv/bin/python" &&
        -x "$root/venv/bin/vllm-router" &&
        -s "$root/build-receipt.json" && -s "$root/build.log" && -s "$root/packages.txt" ]]; then
    printf 'Colocated CacheBlend runtime ready at %s\n' "$root"
    exit 0
  fi
  printf 'Existing build receipt differs from this checkout. Use a fresh job directory.\n' >&2
  exit 1
fi
if ! git -C "$source_dir" diff --quiet HEAD --; then
  printf 'The job checkout has tracked edits. Commit the intended source and stage a fresh clone.\n' >&2
  exit 1
fi

export PATH="$HOME/.local/bin:$PATH"
unset PYTHONPATH PYTHONHOME SETUPTOOLS_SCM_PRETEND_VERSION VLLM_DOCKER_BUILD_CONTEXT \
  VLLM_USE_PRECOMPILED VLLM_USE_PRECOMPILED_RUST VLLM_PRECOMPILED_WHEEL_LOCATION \
  VLLM_PRECOMPILED_WHEEL_COMMIT VLLM_PRECOMPILED_WHEEL_VARIANT
build_tmp="${ES2_PD_BUILD_TMPDIR:-$root/tmp}"
mkdir -p -- "$build_tmp"
TMPDIR="$(cd -- "$build_tmp" && pwd -P)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TMPDIR
export UV_CACHE_DIR="$common/uv-cache" UV_PYTHON_INSTALL_DIR="$common/uv-python"
export UV_PYTHON_CACHE_DIR="$common/uv-python-cache" UV_LINK_MODE=copy
export HF_HOME="$common/huggingface" HF_HUB_CACHE="$common/huggingface/hub"
export XDG_CACHE_HOME="$root/cache"

vllm_source="$source_dir/third_party/checkouts/vllm"
lmcache_source="$source_dir/third_party/checkouts/lmcache"
inprocess_source="$source_dir/third_party/checkouts/lmcache_inprocess"
venv="$root/venv"
python="$venv/bin/python"

(
  printf 'Building %s from EvidenceStore commit %s on %s\n' "$deployment" "$commit" "$host"
  printf 'Build temporary directory %s\n' "$TMPDIR"
  df -h "$root" "$common" "$TMPDIR"
  command -v uv
  if [[ -z "${CC:-}${CXX:-}" ]] && command -v gcc-13 g++-13 >/dev/null; then
    export CC=gcc-13 CXX=g++-13
  fi
  CC="$(command -v "${CC:-gcc}")"
  CXX="$(command -v "${CXX:-g++}")"
  export CC CXX
  for compiler in "$CC" "$CXX"; do
    version="$("$compiler" -dumpfullversion -dumpversion)"
    if ! [[ "$version" =~ ^[0-9]+(\.[0-9]+)*$ ]] || (( ${version%%.*} < 13 )); then
      printf 'Use GCC/G++ 13 or newer. %s reports %s. Set CC and CXX for this job.\n' "$compiler" "$version" >&2
      exit 1
    fi
  done
  export CUDAHOSTCXX="$CXX" MAX_JOBS="${MAX_JOBS:-4}" NVCC_THREADS="${NVCC_THREADS:-1}"
  uv --no-config venv --clear --python 3.12.14 "$venv"
  export PATH="$venv/bin:$PATH"
  uv --no-config pip install --python "$python" --only-binary vllm-router 'vllm-router==0.1.17'
  "$venv/bin/vllm-router" --help >/dev/null
  uv --no-config pip install --python "$python" --torch-backend=cu132 \
    -r "$vllm_source/requirements/build/cuda.txt" 'cuda-toolkit[nvcc,cccl,crt,nvvm]==13.2.1'
  CUDA_HOME="$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cu13")')"
  export CUDA_HOME CUDAToolkit_ROOT="$CUDA_HOME" CUDA_INC_PATH="$CUDA_HOME/include/cccl"
  export PATH="$CUDA_HOME/bin:$PATH"
  # The CUDA wheels can ship versioned libraries without the names CMake links against.
  for library in libcudart libnvrtc; do
    link="$CUDA_HOME/lib/$library.so"
    if [[ ! -e "$link" ]]; then
      if [[ ! -f "$link.13" ]]; then
        printf 'CUDA 13.2 is missing %s and %s.\n' "$link" "$link.13" >&2
        exit 1
      fi
      ln -sfn "$library.so.13" "$link"
    fi
  done
  cuda_version="$("$CUDA_HOME/bin/nvcc" --version)"
  printf '%s\n' "$cuda_version"
  if [[ "$cuda_version" != *'release 13.2,'* ]]; then
    printf 'Expected CUDA 13.2 nvcc under %s.\n' "$CUDA_HOME" >&2
    exit 1
  fi
  TORCH_CUDA_ARCH_LIST="$("$python" - "$worker_count" <<'PY'
import sys

import torch

count = int(sys.argv[1])
if torch.version.cuda != "13.2" or torch.cuda.device_count() != count:
    raise SystemExit(f"Expected PyTorch CUDA 13.2 and {count} visible GPUs")
capabilities = {torch.cuda.get_device_capability(i) for i in range(count)}
print(";".join(f"{major}.{minor}" for major, minor in sorted(capabilities)))
PY
)"
  export TORCH_CUDA_ARCH_LIST VLLM_TARGET_DEVICE=cuda
  printf 'Compiling vLLM for CUDA architectures %s with MAX_JOBS=%s\n' "$TORCH_CUDA_ARCH_LIST" "$MAX_JOBS"
  # Use the pinned vLLM base version with the job's EvidenceStore commit as its local version.
  VLLM_VERSION_OVERRIDE="${VLLM_VERSION_OVERRIDE:-0.34.0rc1.dev849+source.g${commit:0:12}}" \
    uv --no-config --verbose pip install --python "$python" --torch-backend=cu132 \
    --no-build-isolation --editable "$vllm_source"

  uv --no-config pip install --python "$python" -r "$lmcache_source/requirements/build.txt"
  # The recorded core revision describes as v0.5.9-74; setuptools-scm yields 0.5.10.dev74.
  SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE=0.5.10.dev74 \
    BUILD_WITH_CUDA=1 NO_GPU_EXT=0 LMCACHE_CUDA_MAJOR=13 \
    uv --no-config pip install --python "$python" --torch-backend=cu132 \
    --no-build-isolation "$lmcache_source"
  SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE_INPROCESS=0.1.0rc4 \
    uv --no-config pip install --python "$python" --no-build-isolation --no-deps "$inprocess_source"
  uv --no-config pip check --python "$python"
  uv --no-config pip freeze --python "$python" > "$root/packages.txt"

  "$python" - "$source_dir" "$root" "$commit" "$deployment" "$SLURM_JOB_ID" "$host" <<'PY'
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import lmcache.cuda_ops
import torch
import vllm
from lmcache.integration.vllm.vllm_v1_adapter import LMCacheConnectorV1Impl
from lmcache.inprocess.integration.vllm.vllm_v1_adapter import LMCacheConnectorV1Impl as InProcessAdapter
from vllm import _C_stable_libtorch

source, root, commit, deployment, job, host = sys.argv[1:]
root = Path(root)
source = Path(source)
if not Path(vllm.__file__).resolve().is_relative_to(source / "third_party/checkouts/vllm"):
    raise SystemExit("vLLM must import from the job checkout")
native = {
    "vllm": str(Path(_C_stable_libtorch.__file__).resolve()),
    "lmcache": str(Path(lmcache.cuda_ops.__file__).resolve()),
}
if not hasattr(torch.ops._C_cache_ops, "reshape_and_cache_flash"):
    raise SystemExit("vLLM CUDA KV-cache operator is unavailable")
packages = ["vllm", "torch", "lmcache", "lmcache_inprocess", "vllm-router"]
if LMCacheConnectorV1Impl is not InProcessAdapter:
    raise SystemExit("vLLM's LMCache adapter must resolve to the in-process implementation")
if any(not Path(path).is_relative_to(root) for path in native.values()):
    raise SystemExit("CUDA extensions must load from the job directory")

pins = {}
for row in (source / "third_party/upstream/sources.tsv").read_text().splitlines():
    name, upstream_commit, tree = row.split("\t")
    pins[name] = {"commit": upstream_commit, "tree": tree}
receipt = {
    "build_mode": "source",
    "project_commit": commit,
    "upstream_base": pins,
    "deployment": deployment,
    "slurm_job_id": job,
    "host": host,
    "versions": {package: version(package) for package in packages},
    "native_extensions": native,
    "torch_cuda": torch.version.cuda,
    "cuda_architectures": os.environ["TORCH_CUDA_ARCH_LIST"],
    "nvcc": subprocess.check_output(["nvcc", "--version"], text=True).strip(),
    "cxx": subprocess.check_output([os.environ["CXX"], "--version"], text=True).splitlines()[0],
}
(root / "build-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
PY
) 2>&1 | tee "$root/build.log"

printf '%s\n' "$commit" > "$root/runtime-ready.tmp"
mv -f -- "$root/runtime-ready.tmp" "$root/runtime-ready"
printf 'Colocated CacheBlend runtime ready at %s\n' "$root"
