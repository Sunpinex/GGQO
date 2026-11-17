#!/usr/bin/env bash
set -u
sleep 120
echo "== nvcc procs =="
pgrep -c nvcc || echo 0
cd /home/xsy/GGQO/pgdata || exit 1
d=$(ls -dt .pgstrom_fatbin_build_* | head -1)
echo "dir=$d"; ls "$d"/*.fatbin 2>/dev/null || echo no-fatbin
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X -c "EXPLAIN (ANALYZE) SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey" 2>&1 | grep -E "GpuJoin|GpuScan|Execution Time" | head -5
grep "GGQO_GJ flags" /home/xsy/pg.log | tail -2
