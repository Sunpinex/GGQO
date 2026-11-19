#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-05.sql | sed 's/;$//')"
$PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.device_map='scan:1=gpu;scan:2=gpu;scan:3=gpu;scan:4=gpu;scan:5=gpu;scan:6=gpu;join:1,2=gpu;join:1,2,3=gpu;join:1,2,3,4=gpu;join:1,2,3,4,5=gpu;join:1,2,3,4,5,6=gpu';" \
  -c "SET pg_strom.join_order='1,2,3,4,5,6';" \
  -c "SET max_parallel_workers_per_gather=2;" \
  -c "SET pg_strom.enable_gpucache='on';" \
  -c "SET pg_strom.pinned_inner_buffer_threshold='0';" \
  -c "EXPLAIN (COSTS, VERBOSE) $Q" | grep -E "Gpu|Custom Scan|Join" | head -20
