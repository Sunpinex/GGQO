#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
grep -n "AddCustomPath" src/gpu_scan.c | head -10
grep -n "set_rel_pathlist_hook" src/gpu_scan.c | head -5
grep -n "static void" src/gpu_scan.c | head -10
