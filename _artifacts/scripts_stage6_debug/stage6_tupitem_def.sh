#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
grep -n "kern_tupitem" src/cuda_common.h | head -10
line=$(grep -n "kern_tupitem;" src/cuda_common.h | head -1 | cut -d: -f1)
echo "line=$line"
sed -n "$((line-12)),$((line+3))p" src/cuda_common.h
