#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/job/queries/job-001.sql | sed 's/;$//')"
$PSQL -p 5433 -d job -X \
  -c "SET pg_strom.device_map='scan:1=gpu;scan:2=gpu;scan:3=gpu;scan:4=gpu;scan:5=gpu;join:1,3=gpu;join:1,3,4=gpu;join:1,2,3,4=gpu;join:1,2,3,4,5=gpu';" \
  -c "SET pg_strom.join_order='1,3,4,2,5';" \
  -c "SET pg_strom.enable_fusion='on';" \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "EXPLAIN (ANALYZE) $Q" | grep -E "Gpu|Scan|Join|Execution Time" | head -15
