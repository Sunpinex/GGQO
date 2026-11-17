#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X <<'SQL'
SET max_parallel_workers_per_gather=0;
SET pg_strom.force_device='gpu';
EXPLAIN (COSTS) SELECT count(*) FROM inner_t;
EXPLAIN (COSTS) SELECT count(*) FROM outer_t;
SQL
