#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '用法：%s [--out 新建CSV文件]\n省略 --out 时将 CSV 写到标准输出。\n' "$0"
}

if [[ $# -eq 1 && ( $1 == --help || $1 == -h ) ]]; then
    usage
    exit 0
fi

output=""
if (( $# > 0 )); then
    if [[ $# -ne 2 || $1 != --out || -z $2 ]]; then
        usage >&2
        exit 2
    fi
    output="$2"
    if [[ -e $output || -L $output ]]; then
        printf '输出路径已存在：%s\n' "$output" >&2
        exit 1
    fi
fi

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

"$nvcc" -std=c++17 -O2 -o "$binary" "$script_dir/bandwidth.cu" >&2
if [[ -z $output ]]; then
    "$binary"
else
    output_dir="$(dirname -- "$output")"
    mkdir -p -- "$output_dir"
    (
        csv="$(mktemp -- "$output_dir/.ggqo-bandwidth.XXXXXXXX")"
        trap 'rm -f -- "$csv"' EXIT
        "$binary" > "$csv"
        ln -T -- "$csv" "$output"
    )
fi
