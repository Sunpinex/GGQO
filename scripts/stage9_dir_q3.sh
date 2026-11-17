#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-03.sql | sed 's/;$//')"
BASE="SET pg_strom.device_map='scan:1=gpu;scan:2=gpu;scan:3=gpu;join:1,2=gpu;join:1,2,3=gpu'; SET pg_strom.join_order='1,2,3'; SET pg_strom.enable_gpupreagg='off'; SET max_parallel_workers_per_gather=0;"
for B in "" "1,2=1" "1,2,3=1,2" "1,2=1;1,2,3=1,2"; do
  echo "== build='$B' =="
  if [ -z "$B" ]; then BD="SET pg_strom.join_build='';"; else BD="SET pg_strom.join_build='$B';"; fi
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.device_map='scan:1=gpu;scan:2=gpu;scan:3=gpu;join:1,2=gpu;join:1,2,3=gpu';" \
    -c "SET pg_strom.join_order='1,2,3';" \
    -c "$BD" \
    -c "SET pg_strom.enable_gpupreagg='off';" \
    -c "SET max_parallel_workers_per_gather=0;" \
    -c "EXPLAIN (ANALYZE) $Q" | grep -E "GpuJoin|GpuPreAgg|Outer Hash|Inner Hash|Execution Time" | head -8
done
