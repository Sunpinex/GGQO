#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="SELECT count(*), max(b.pad) FROM lineitem l JOIN big_wide b ON l.l_partkey = b.id"
echo "== plan =="
$PSQL -p 5433 -d tpch -X -c "EXPLAIN (COSTS) $Q" | head -15
echo "== count(pad) plan =="
Q2="SELECT count(b.pad) FROM lineitem l JOIN big_wide b ON l.l_partkey = b.id"
$PSQL -p 5433 -d tpch -X -c "EXPLAIN (COSTS) $Q2" | head -15
