#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
grep -rn "typedef struct" src/xpu_common.h | grep -i tup | head -5
grep -rn "kern_tupitem" src/xpu_common.h | head -10
line=$(grep -n "kern_tupitem;" src/xpu_common.h | head -1 | cut -d: -f1)
echo "line=$line"
if [ -n "${line:-}" ]; then sed -n "$((line-14)),$((line))p" src/xpu_common.h; fi
