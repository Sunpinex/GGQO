#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
grep -n "GpuJoinAddCustomPath" src/gpu_join.c | head
grep -n "tryAddSimpleGpuJoinPath" src/gpu_join.c | head
grep -n "tryAddSortedGpuJoinPath" src/gpu_join.c | head
