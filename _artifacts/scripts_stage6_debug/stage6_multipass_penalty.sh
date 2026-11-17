#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
expr="i.c1"
for n in $(seq 2 50); do expr="$expr+i.c$n"; done
Q="SELECT count(*), sum($expr) FROM outer_t o JOIN inner_t i ON o.k = i.k"
for dp in 100 1000; do
  echo "== device_penalty=$dp =="
  $PSQL -p 5433 -d tpch -X \
    -c "SET max_parallel_workers_per_gather=0;" \
    -c "SET pg_strom.force_device='gpu';" \
    -c "SET pg_strom.device_penalty=$dp;" \
    -c "SET pg_strom.cpu_fallback='off';" \
    -c "SET pg_strom.enable_gpupreagg='off';" \
    -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
    -c "SET pg_strom.pinned_inner_buffer_partition_size='1024MB';" \
    -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "ERROR|Execution Time|GpuJoin buffer|GpuScan" | head -5
  grep "GGQO_PIN code=size_ok" /home/xsy/pg.log | tail -2
  grep "GGQO_PINNED" /home/xsy/pg.log | tail -2 | sed 's/.*GGQO_PINNED/GGQO_PINNED/'
done
