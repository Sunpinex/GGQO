#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
echo "== setup common =="
sed -n '2099,2175p' src/gpu_service.c
echo "== includes gpu_device =="
head -30 src/gpu_device.c
