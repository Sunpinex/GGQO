#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-upstream || exit 1
grep -rn "reconstruction" src/*.c | head -20
echo "== callers =="
grep -rn "__setupGpuJoinPinnedInnerBufferReconstruct" src/*.c
