#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-upstream || exit 1
grep -n "__setupGpuJoinPinnedInnerBufferCommon" src/gpu_service.c
line=$(grep -n "^__setupGpuJoinPinnedInnerBufferCommon" src/gpu_service.c | head -1 | cut -d: -f1)
echo "line=$line"
if [ -n "${line:-}" ]; then sed -n "$((line)),$((line+60))p" src/gpu_service.c; fi
