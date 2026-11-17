#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
grep -rn "} kern_tupitem" src/*.h | head -3
line=$(grep -n "} kern_tupitem" src/cuda_common.h | head -1 | cut -d: -f1)
echo "line=$line"
if [ -n "${line:-}" ]; then sed -n "$((line-10)),$((line))p" src/cuda_common.h; fi
