#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="SELECT count(*), max(b.pad) FROM lineitem l JOIN big_wide b ON l.l_partkey = b.id"
for ord in "1,5" "5,1"; do
  echo "== join_order=$ord =="
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
    -c "SET pg_strom.pinned_inner_buffer_partition_size='1024MB';" \
    -c "SET pg_strom.join_order='$ord';" \
    -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "ERROR|Execution Time" | head -3
  grep "GGQO_PINNED" /home/xsy/pg.log | tail -2 | sed 's/.*GGQO_PINNED/GGQO_PINNED/'
done
