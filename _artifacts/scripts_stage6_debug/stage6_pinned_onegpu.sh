#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
for dm in "0" "0,1"; do
  echo "== device_map=$dm =="
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.device_map='$dm';" \
    -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
    -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "ERROR|Execution Time" | head -3
  grep "GGQO_PINNED" /home/xsy/pg.log | tail -2 | sed 's/.*GGQO_PINNED/GGQO_PINNED/'
done
