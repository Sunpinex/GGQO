#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.enable_gpupreagg='off';" \
  -c "EXPLAIN SELECT c_custkey FROM customer" | head -8
