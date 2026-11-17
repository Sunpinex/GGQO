#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
grep -rn "heterodb_extra_init_module" src/*.c
grep -n "HETERODB_EXTRA" src/*.h src/*.c | head -5
echo "== caller context =="
line=$(grep -n "heterodb_extra_init_module" src/main.c | head -1 | cut -d: -f1)
if [ -n "${line:-}" ]; then sed -n "$((line-15)),$((line+8))p" src/main.c; fi
