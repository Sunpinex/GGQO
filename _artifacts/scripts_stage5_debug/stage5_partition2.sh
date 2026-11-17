#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="SELECT o_orderdate, count(*) FROM orders_p_v1 GROUP BY o_orderdate;"
echo "== partitionwise preagg on =="
$PSQL -p 5433 -d tpch -X -c "SET pg_strom.enable_partitionwise_gpupreagg = on;" \
  -c "EXPLAIN (ANALYZE, VERBOSE) $Q" | grep -E "Append|GpuPreAgg|GpuScan|Execution Time" | head -25
echo "== partitionwise preagg off =="
$PSQL -p 5433 -d tpch -X -c "SET pg_strom.enable_partitionwise_gpupreagg = off;" \
  -c "EXPLAIN (ANALYZE, VERBOSE) $Q" | grep -E "Append|GpuPreAgg|GpuScan|Execution Time" | head -25
