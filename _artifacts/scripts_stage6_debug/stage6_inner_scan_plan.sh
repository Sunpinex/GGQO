#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.force_device='gpu';" \
  -c "SET pg_strom.enable_gpupreagg='off';" \
  -c "EXPLAIN (COSTS) SELECT count(*) FROM inner_t" | head -8
