#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
echo "== pinned refs =="
grep -rn "pinned_inner_buffer\|Pinned\|PINNED" src/gpu_join.c src/gpu_preagg.c src/gpu_service.c 2>/dev/null | head -30
echo "== cuda mem info =="
grep -rn "cuMemGetInfo\|cudaMemGetInfo" src/*.c | head -10
echo "== kernel launch =="
grep -rn "cuLaunchKernel" src/*.c | head -10
