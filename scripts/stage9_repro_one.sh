#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="SELECT count(*) FROM lineitem l JOIN supplier s ON l.l_suppkey = s.s_suppkey"
$PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.device_map='scan:1=gpu;scan:2=gpu;join:1,2=gpu';" \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.explain_developer_mode=on;" \
  -c "SET pg_strom.join_order='1,2';" \
  -c "EXPLAIN (ANALYZE, FORMAT JSON) $Q" 2>&1 | head -12
