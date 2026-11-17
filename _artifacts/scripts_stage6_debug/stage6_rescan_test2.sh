#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
expr="i.c1"
for n in $(seq 2 200); do expr="$expr+i.c$n"; done
Q="SELECT count(*), sum($expr) FROM outer_t o JOIN inner_t i ON o.k = i.k"
run() {
  local label="$1"; shift
  echo "== $label =="
  /usr/bin/time -f "wall=%e" $PSQL -p 5433 -d tpch -X "$@" -Atc "$Q" 2>&1 | tail -4
  grep "GGQO_PINNED" /home/xsy/pg.log | tail -1 | sed 's/.*GGQO_PINNED/GGQO_PINNED/'
}
run "non-pinned" -c "SET pg_strom.cuda_stack_limit=64;"
run "pinned single 2048MB" \
  -c "SET pg_strom.cuda_stack_limit=64;" \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.cpu_fallback='off';" \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "SET pg_strom.pinned_inner_buffer_partition_size='2048MB';"
run "pinned multi 1024MB" \
  -c "SET pg_strom.cuda_stack_limit=64;" \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.cpu_fallback='off';" \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "SET pg_strom.pinned_inner_buffer_partition_size='1024MB';"
