#!/usr/bin/env bash
set -u
CUDA_LAUNCH_BLOCKING=1 bash /home/xsy/GGQO/restart_db.sh
sleep 2
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
$PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.pinned_inner_buffer_threshold = '1MB';" \
  -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "ERROR|Execution Time" | head -3
echo "== assert lines =="
grep -iE "assert|device-side|out-of-bounds" /home/xsy/pg.log | tail -10
/home/xsy/.conda/envs/ggqo/bin/pg_isready -h /tmp -p 5433
