#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="SELECT o_custkey, count(*) FROM orders GROUP BY 1 ORDER BY 2 DESC LIMIT 10"
for th in 1MB 64MB; do
  echo "== threshold $th =="
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.pinned_inner_buffer_threshold = '$th';" \
    -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "Pinned|GpuPreAgg|buffer|Execution Time|ERROR" | head -8
done
/home/xsy/.conda/envs/ggqo/bin/pg_isready -h /tmp -p 5433
