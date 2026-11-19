#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
for CACHE in off on; do
  echo "== cache=$CACHE =="
  $PSQL -p 5433 -d tpch -X \
    -c "SET max_parallel_workers_per_gather=0;" \
    -c "SET pg_strom.enable_gpucache='$CACHE';" \
    -c "SET pg_strom.pinned_inner_buffer_threshold='2MB';" \
    -c "EXPLAIN (ANALYZE) $Q" >/tmp/pin_$CACHE.out 2>/tmp/pin_$CACHE.err || true
  head -2 /tmp/pin_$CACHE.err
  grep "Execution Time" /tmp/pin_$CACHE.out | head -1
done
