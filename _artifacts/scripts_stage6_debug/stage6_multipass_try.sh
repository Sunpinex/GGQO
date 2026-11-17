#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X -Atc "select count(*) from big_build" 2>/dev/null || echo "no big_build"
Q1="SELECT count(*), max(b.pad) FROM lineitem l JOIN big_build b ON l.l_partkey=b.id"
Q2="SELECT count(*), max(b.pad) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey JOIN big_build b ON l.l_partkey=b.id"
for tag in q1 q2; do
  echo "== $tag =="
  if [ "$tag" = q1 ]; then Q=$Q1; else Q=$Q2; fi
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
    -c "SET pg_strom.pinned_inner_buffer_partition_size='1024MB';" \
    -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "ERROR|Execution Time" | head -3
  grep "GGQO_PINNED" /home/xsy/pg.log | tail -2
done
