#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-16.sql | sed 's/;$//')"
$PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.device_map='scan@0:1=gpu;scan@0:2=gpu;join@0:1,2=gpu';" \
  -c "SET pg_strom.join_order='1,2';" \
  -c "SET max_parallel_workers_per_gather=2;" \
  -c "SET pg_strom.enable_gpucache='on';" \
  -c "SET pg_strom.pinned_inner_buffer_threshold='0';" \
  -c "SET enable_mergejoin='off';" \
  -c "SET enable_nestloop='off';" \
  -c "EXPLAIN (COSTS, VERBOSE) $Q" | grep -E "Gpu|Custom Scan|Hash Join|Seq Scan" | head -12
