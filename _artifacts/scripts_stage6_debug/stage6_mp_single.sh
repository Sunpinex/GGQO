#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
expr="i.c1"
for n in $(seq 2 50); do expr="$expr+i.c$n"; done
Q="SELECT count(*), sum($expr) FROM outer_t o JOIN inner_t i ON o.k = i.k"
for ps in 2048MB 1024MB; do
  echo "== partition_size=$ps =="
  $PSQL -p 5433 -d tpch -X \
    -c "SET max_parallel_workers_per_gather=0;" \
    -c "SET pg_strom.cpu_fallback='off';" \
    -c "SET pg_strom.enable_gpupreagg='off';" \
    -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
    -c "SET pg_strom.pinned_inner_buffer_partition_size='$ps';" \
    -Atc "$Q" 2>&1 | tail -5
  grep "GGQO_PINNED" /home/xsy/pg.log | tail -1 | sed 's/.*GGQO_PINNED/GGQO_PINNED/'
done
