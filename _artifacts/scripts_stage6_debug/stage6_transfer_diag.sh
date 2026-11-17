#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
for Q in \
 "SELECT count(*) FROM lineitem l JOIN part p ON l.l_partkey = p.p_partkey" \
 "SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey"; do
  echo "== $Q =="
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.force_device='gpu'; SET max_parallel_workers_per_gather=0; SET pg_strom.join_order='1,2';" \
    -c "EXPLAIN (ANALYZE, VERBOSE) $Q" | grep -E "GpuJoin|GpuScan|Hash Join|Nested Loop|buffer usage|Execution Time" | head -12
done
