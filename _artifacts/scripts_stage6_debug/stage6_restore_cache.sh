#!/usr/bin/env bash
set -u
pkill -f "pgstrom_fatbin_build_PyaFRk" 2>/dev/null || true
pkill -x nvcc 2>/dev/null || true
sleep 2
cd /home/xsy/GGQO/pg-strom-master || exit 1
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage6_revert_row.py .
source /home/xsy/GGQO/env.sh
make -C src -j32 2>&1 | tail -2
make -C src install 2>&1 | tail -1
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d postgres -c "ALTER SYSTEM RESET pg_strom.cuda_toolkit_basedir;"
bash /home/xsy/GGQO/restart_db.sh
sleep 10
$PSQL -p 5433 -d tpch -X -c "EXPLAIN (ANALYZE) SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey" 2>&1 | grep -E "GpuJoin|GpuScan|Execution Time" | head -5
grep "GGQO_GJ flags" /home/xsy/pg.log | tail -2
