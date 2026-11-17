#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
grep -n "larger than GPUs" src/*.c
line=$(grep -n "larger than GPUs" src/gpu_join.c | head -1 | cut -d: -f1)
if [ -n "${line:-}" ]; then sed -n "$((line-12)),$((line+4))p" src/gpu_join.c; fi
