#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
expr="i.c1"
for n in $(seq 2 50); do expr="$expr+i.c$n"; done
Q="SELECT count(*), sum($expr) FROM outer_t o JOIN inner_t i ON o.k = i.k"
$PSQL -p 5433 -d tpch -X <<SQL
SET max_parallel_workers_per_gather=0;
SET pg_strom.force_device='gpu';
SET pg_strom.enable_gpupreagg='off';
SET pg_strom.cost_override='scan:2=0,10';
SET pg_strom.join_order='1,2';
SET pg_strom.cpu_fallback='off';
SET pg_strom.pinned_inner_buffer_threshold='1MB';
SET pg_strom.pinned_inner_buffer_partition_size='1024MB';
EXPLAIN (ANALYZE, VERBOSE) $Q;
SQL
grep "GGQO_PIN" /home/xsy/pg.log | tail -3
grep "GGQO_PINNED" /home/xsy/pg.log | tail -3 | sed 's/.*GGQO_PINNED/GGQO_PINNED/'
