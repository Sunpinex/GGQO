#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X <<'SQL'
SET max_parallel_workers_per_gather=2;
EXPLAIN (FORMAT JSON) SELECT count(*) FROM partsupp;
SQL
