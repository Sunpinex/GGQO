#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
for t in customer lineitem; do
  echo "== $t =="
  $PSQL -p 5433 -d tpch -X -c "SET max_parallel_workers_per_gather=0;" -c "EXPLAIN SELECT COUNT(*) FROM $t" | head -8
done
