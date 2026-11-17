#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d postgres -c "ALTER SYSTEM SET pg_strom.cuda_toolkit_basedir = '/usr/local/cuda-11.8';"
bash /home/xsy/GGQO/restart_db.sh
sleep 6
$PSQL -p 5433 -d tpch -X -c "EXPLAIN (ANALYZE) SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey" 2>&1 | grep -E "GpuJoin|GpuScan|Execution Time" | head -5
grep "GGQO_GJ flags" /home/xsy/pg.log | tail -2
grep "GPU code build error" /home/xsy/pg.log | tail -2
