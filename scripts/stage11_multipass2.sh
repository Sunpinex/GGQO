#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
for T in 1MB 2MB; do
  echo "== pinned $T =="
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.device_map='scan:1=gpu;scan:2=gpu;scan:3=gpu;scan:4=gpu;join:1,2=gpu;join:1,2,3=gpu;join:1,2,3,4=gpu';" \
    -c "SET pg_strom.join_order='1,2,3,4';" \
    -c "SET pg_strom.pinned_inner_buffer_threshold='$T';" \
    -c "SET pg_strom.enable_fusion='off';" \
    -c "SET pg_strom.enable_gpupreagg='off';" \
    -c "SET pg_strom.explain_developer_mode='on';" \
    -c "SET max_parallel_workers_per_gather=0;" \
    -c "EXPLAIN (ANALYZE) $Q" | grep -Ei "partition|multi|pinned|execution time" | head -12
done
