#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
expr="b.c1"
for n in $(seq 2 50); do expr="$expr+b.c$n"; done
Q="SELECT count(*), sum($expr) FROM outer_big o JOIN build_big b ON o.k = b.k"
run() {
  local label="$1"; shift
  echo "== $label =="
  /usr/bin/time -f "wall=%e" $PSQL -p 5433 -d tpch -X "$@" -Atc "$Q" 2>&1 | tail -5
  grep "GGQO_PINNED" /home/xsy/pg.log | tail -1 | sed 's/.*GGQO_PINNED/GGQO_PINNED/'
}
run "non-pinned"
run "pinned single 8192MB" \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.cpu_fallback='off';" \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "SET pg_strom.pinned_inner_buffer_partition_size='8192MB';"
run "pinned two 4096MB" \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.cpu_fallback='off';" \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "SET pg_strom.pinned_inner_buffer_partition_size='4096MB';"
run "pinned seven 1024MB" \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.cpu_fallback='off';" \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "SET pg_strom.pinned_inner_buffer_partition_size='1024MB';"
