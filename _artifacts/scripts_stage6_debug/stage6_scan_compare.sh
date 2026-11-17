#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
for t in lineitem outer_t inner_t; do
  echo "== $t =="
  $PSQL -p 5433 -d tpch -X \
    -c "SET max_parallel_workers_per_gather=0;" \
    -c "SET pg_strom.force_device='gpu';" \
    -c "EXPLAIN (COSTS) SELECT count(*) FROM $t" | grep -E "GpuScan|Seq Scan" | head -2
done
