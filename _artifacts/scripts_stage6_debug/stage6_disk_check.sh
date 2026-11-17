#!/usr/bin/env bash
set -u
df -h /home/xsy | tail -1
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -Atc "select 'big_wide', pg_size_pretty(pg_total_relation_size('big_wide'))"
$PSQL -p 5433 -d tpch -Atc "select 'big_build', pg_size_pretty(pg_total_relation_size('big_build'))"
$PSQL -p 5433 -d tpch -Atc "select 'lineitem', pg_size_pretty(pg_total_relation_size('lineitem'))"
