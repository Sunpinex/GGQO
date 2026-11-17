#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X <<'SQL'
CREATE TABLE IF NOT EXISTS big_wide AS
  SELECT i AS id, repeat('y', 2000) AS pad FROM generate_series(1, 1500000) i;
ANALYZE big_wide;
SQL
Q="SELECT count(*), max(b.pad) FROM lineitem l JOIN big_wide b ON l.l_partkey = b.id"
for th in 64MB 1MB; do
  echo "== threshold $th =="
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.pinned_inner_buffer_threshold='$th';" \
    -c "SET pg_strom.pinned_inner_buffer_partition_size='1024MB';" \
    -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "ERROR|Execution Time" | head -3
  grep "GGQO_PINNED" /home/xsy/pg.log | tail -1
done
