#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
expr="d.c1"
for n in $(seq 2 50); do expr="$expr+d.c$n"; done
Q="SELECT count(*), sum($expr) FROM outer_t o JOIN pin_dim d ON o.k = d.k"
run() {
  local label="$1"; shift
  echo "== $label =="
  /usr/bin/time -f "wall=%e" $PSQL -p 5433 -d tpch -X "$@" -Atc "$Q" 2>&1 | tail -5
  grep "GGQO_PINNED" /home/xsy/pg.log | tail -1 | sed 's/.*GGQO_PINNED/GGQO_PINNED/'
}
run "managed (threshold 0)" \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.cpu_fallback='off';" \
  -c "SET pg_strom.pinned_inner_buffer_threshold='0';"
run "pinned single 4096MB" \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.cpu_fallback='off';" \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "SET pg_strom.pinned_inner_buffer_partition_size='4096MB';"
run "pinned two 1024MB" \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.cpu_fallback='off';" \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "SET pg_strom.pinned_inner_buffer_partition_size='1024MB';"
