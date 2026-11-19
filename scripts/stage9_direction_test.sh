#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey"
for DIR in "" "1,2=swap"; do
  echo "== direction='$DIR' =="
  if [ -z "$DIR" ]; then
    D="SET pg_strom.join_direction='';"
  else
    D="SET pg_strom.join_direction='$DIR';"
  fi
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.device_map='scan:1=gpu;scan:2=gpu;join:1,2=gpu';" \
    -c "SET pg_strom.enable_gpupreagg='off';" \
    -c "SET pg_strom.join_order='1,2';" \
    -c "$D" \
    -c "SET max_parallel_workers_per_gather=0;" \
    -c "EXPLAIN (ANALYZE, COSTS) $Q" | grep -E "Custom Scan|Outer Hash|Inner Hash|Execution Time|Seq Scan" | head -8
done
