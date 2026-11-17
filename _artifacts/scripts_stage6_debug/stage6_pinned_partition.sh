#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
for ps in 8MB 16MB 32MB; do
  echo "== partition_size=$ps =="
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.pinned_inner_buffer_threshold = '1MB';" \
    -c "SET pg_strom.pinned_inner_buffer_partition_size = '$ps';" \
    -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "Execution Time|ERROR" | head -3
  grep "GGQO_PINNED" /home/xsy/pg.log | tail -1
  /home/xsy/.conda/envs/ggqo/bin/pg_isready -h /tmp -p 5433 >/dev/null && echo ready || echo not-ready
done
