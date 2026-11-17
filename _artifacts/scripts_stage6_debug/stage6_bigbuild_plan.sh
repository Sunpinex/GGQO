#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey JOIN big_build b ON l.l_partkey=b.id"
$PSQL -p 5433 -d tpch -X -c "SET pg_strom.force_device='gpu';" -c "EXPLAIN (COSTS) $Q" | head -22
