#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.enable_gpupreagg='off';" \
  -c "EXPLAIN SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey" | head -12
