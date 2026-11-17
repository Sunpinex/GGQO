#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
expr="i.c1"
for n in $(seq 2 50); do expr="$expr+i.c$n"; done
Q="SELECT count(*), sum($expr) FROM outer_t o JOIN inner_t i ON o.k = i.k"
for th in 64MB 1MB; do
  echo "== serial, preagg off, threshold $th =="
  $PSQL -p 5433 -d tpch -X \
    -c "SET max_parallel_workers_per_gather=0;" \
    -c "SET pg_strom.cpu_fallback='off';" \
    -c "SET pg_strom.enable_gpupreagg='off';" \
    -c "SET pg_strom.pinned_inner_buffer_threshold='$th';" \
    -c "SET pg_strom.pinned_inner_buffer_partition_size='1024MB';" \
    -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "ERROR|Execution Time|GpuJoin buffer" | head -4
  grep "GGQO_PINNED" /home/xsy/pg.log | tail -3 | sed 's/.*GGQO_PINNED/GGQO_PINNED/'
done
