#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-upstream || exit 1
grep -n "kern_buffer_reconstruction" src/gpu_service.c
echo "== partition fn =="
line=$(grep -n "^__setupGpuJoinPinnedInnerBufferPartitioned" src/gpu_service.c | head -1 | cut -d: -f1)
echo "line=$line"
if [ -n "${line:-}" ]; then sed -n "$((line)),$((line+80))p" src/gpu_service.c; fi
