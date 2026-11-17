#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey = o.o_orderkey JOIN big_build b ON l.l_partkey = b.id"
for th in 64MB 1MB; do
  echo "== threshold $th =="
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.pinned_inner_buffer_threshold='$th';" \
    -c "SET pg_strom.pinned_inner_buffer_partition_size='1024MB';" \
    -c "SET pg_strom.join_order='1,2,3';" \
    -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "Execution Time|ERROR" | head -2
done
echo "== pinned log =="
grep "GGQO_PINNED" /home/xsy/pg.log | tail -4
/home/xsy/.conda/envs/ggqo/bin/pg_isready -h /tmp -p 5433
