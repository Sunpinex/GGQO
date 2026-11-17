#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X -Atc "show pg_strom.device_map"
$PSQL -p 5433 -d tpch -X -Atc "show pg_strom.force_device"
cd /home/xsy/GGQO/pg-strom-master || exit 1
grep -n "device_map" src/main.c | head -8
