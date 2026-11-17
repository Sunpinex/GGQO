#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
cd /home/xsy/GGQO/pg-strom-master || exit 1
source /home/xsy/GGQO/env.sh
make -C src -j32 2>&1 | tail -4
make -C src install 2>&1 | tail -2
PSQL=$PREFIX/bin/psql
$PSQL -p 5433 -d postgres -c "ALTER SYSTEM SET pg_strom.cuda_toolkit_basedir = '$PREFIX';"
bash /home/xsy/GGQO/restart_db.sh
sleep 20
$PSQL -p 5433 -d tpch -X -c "EXPLAIN (ANALYZE) SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey" 2>&1 | grep -E "GpuJoin|GpuScan|Execution Time" | head -5
grep "GGQO_GJ flags" /home/xsy/pg.log | tail -2
grep "GPU code build error" /home/xsy/pg.log | tail -2
