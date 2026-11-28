#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
nvcc="${NVCC:-nvcc}"
if [[ -z ${NVCC:-} ]] && ! command -v nvcc >/dev/null && [[ -x /usr/local/cuda/bin/nvcc ]]; then
    nvcc=/usr/local/cuda/bin/nvcc
fi
if ! command -v "$nvcc" >/dev/null; then
    printf '找不到 CUDA 编译器 %s。请检查 PATH 或设置 NVCC。\n' "$nvcc" >&2
    exit 127
fi

build_dir="$(mktemp -d "${TMPDIR:-/tmp}/ggqo-bandwidth.XXXXXXXX")"
binary="$build_dir/stage6_bandwidth"
trap 'rm -f -- "$binary"; rmdir -- "$build_dir"' EXIT

"$nvcc" -std=c++17 -O2 -o "$binary" "$script_dir/stage6_bandwidth.cu" >&2
"$binary"
