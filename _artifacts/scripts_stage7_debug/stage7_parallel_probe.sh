#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-16.sql | sed 's/;$//')"
$PSQL -p 5433 -d tpch -X \
  -c "SET max_parallel_workers_per_gather=2;" \
  -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "Gather|Workers|Custom Scan|Execution Time" | head -8
