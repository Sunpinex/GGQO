#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
echo "== scan:1=cpu only =="
$PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.device_map='scan:1=cpu';" \
  -c "SET max_parallel_workers_per_gather=2;" \
  -c "EXPLAIN (COSTS) $Q" | grep -E "Scan|Join" | head -12
echo "== scan:1=cpu + join prefixes cpu =="
$PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.device_map='scan:1=cpu;scan:2=gpu;scan:3=gpu;scan:4=gpu;join:1,2=cpu;join:1,2,3=cpu;join:1,2,3,4=cpu';" \
  -c "SET pg_strom.join_order='1,2,3,4';" \
  -c "SET max_parallel_workers_per_gather=2;" \
  -c "EXPLAIN (COSTS) $Q" | grep -E "Scan|Join" | head -12
