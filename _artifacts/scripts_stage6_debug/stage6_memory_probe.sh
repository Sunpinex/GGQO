#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="SELECT count(*) FROM orders o JOIN lineitem l ON o.o_orderkey = l.l_orderkey"
for ord in "1,2" "2,1"; do
  echo "== join_order=$ord =="
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.force_device='gpu'; SET max_parallel_workers_per_gather=0; SET pg_strom.explain_developer_mode=on; SET pg_strom.join_order='$ord';" \
    -c "EXPLAIN (ANALYZE, VERBOSE) $Q" | grep -E "GpuJoin buffer usage|Execution Time|GpuJoin" | head -5
done
