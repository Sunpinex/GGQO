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
EXPLAIN (COSTS) $Q;
SQL
