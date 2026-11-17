#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-upstream || exit 1
grep -n "ggqo_copy_kds_prefix" src/gpu_service.c | head -3
grep -n "__kds->nitems" src/gpu_service.c | head -3
grep -n "failed on cuMemcpyDtoH" src/gpu_service.c | head -3
echo "== log =="
grep "cuMemcpyDtoH" /home/xsy/pg.log | tail -3
grep -i "assert" /home/xsy/pg.log | tail -2
