#!/usr/bin/env bash
set -u
LIB=/home/xsy/.conda/envs/ggqo/lib/pg_strom.so
BAK=/home/xsy/GGQO/backups/src-before-stage3-20261116-204148/pg_strom.so
cp -f "$LIB" /tmp/pg_strom_current.so
ls -l "$BAK" 2>/dev/null || { echo "no backup"; exit 1; }
cp -f "$BAK" "$LIB"
bash /home/xsy/GGQO/restart_db.sh
sleep 10
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X -c "EXPLAIN (ANALYZE) SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey" 2>&1 | grep -E "GpuJoin|GpuScan|Execution Time" | head -5
grep "GGQO_GJ flags" /home/xsy/pg.log | tail -2
grep "PG-Strom version" /home/xsy/pg.log | tail -1
