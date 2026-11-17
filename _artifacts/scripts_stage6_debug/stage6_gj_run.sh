#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="SELECT count(b.pad) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey JOIN big_build b ON l.l_partkey=b.id"
$PSQL -p 5433 -d tpch -X \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.force_device='gpu';" \
  -c "EXPLAIN (COSTS) $Q" >/dev/null 2>&1
echo "== GJ logs =="
grep "GGQO_GJ" /home/xsy/pg.log | tail -12
