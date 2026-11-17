#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X <<'SQL'
CREATE TABLE IF NOT EXISTS big_build AS
  SELECT i AS id, repeat('x', 500) AS pad FROM generate_series(1, 3000000) i;
ANALYZE big_build;
SQL
Q="SELECT count(*) FROM lineitem l JOIN big_build b ON l.l_partkey = b.id"
echo "== native =="
$PSQL -p 5433 -d tpch -X -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "Execution Time|ERROR" | head -2
echo "== pinned 1MB, partition 1024MB =="
$PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "SET pg_strom.pinned_inner_buffer_partition_size='1024MB';" \
  -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "Execution Time|ERROR|GGQO_PINNED" | head -3
echo "== pinned log =="
grep "GGQO_PINNED" /home/xsy/pg.log | tail -3
/home/xsy/.conda/envs/ggqo/bin/pg_isready -h /tmp -p 5433
