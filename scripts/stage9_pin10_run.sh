#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
$PSQL -p 5433 -d tpch -X \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.pinned_inner_buffer_threshold='2MB';" \
  -c "EXPLAIN (ANALYZE) $Q" >/tmp/pin10.out 2>/tmp/pin10.err || true
head -3 /tmp/pin10.err
grep "GGQO_PINLEN" /home/xsy/pg.log | tail -5
