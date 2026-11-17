#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
grep -rn "WAS NOT VALIDATED" src/*.c
line=$(grep -n "WAS NOT VALIDATED" src/gpu_device.c | head -1 | cut -d: -f1)
echo "line=$line"
if [ -n "${line:-}" ]; then sed -n "$((line-40)),$((line+5))p" src/gpu_device.c; fi
