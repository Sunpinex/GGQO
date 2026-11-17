#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey JOIN big_build b ON l.l_partkey = b.id"
for ord in "1,3,2" "3,1,2" "2,3,1"; do
  echo "== join_order=$ord =="
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
    -c "SET pg_strom.pinned_inner_buffer_partition_size='1024MB';" \
    -c "SET pg_strom.join_order='$ord';" \
    -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "Execution Time|ERROR" | head -2
  grep "GGQO_PINNED" /home/xsy/pg.log | tail -1
done
