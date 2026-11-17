#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
cd /home/xsy/GGQO/pg-strom-master || exit 1
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage6_row_final.py .
cp -f src/pg_strom.so $PREFIX/lib/pg_strom.so
cp -f src/*.cu src/*.h $PREFIX/share/pg_strom/
bash /home/xsy/GGQO/restart_db.sh
sleep 30
PSQL=$PREFIX/bin/psql
$PSQL -p 5433 -d tpch -X -c "EXPLAIN (ANALYZE) SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey" 2>&1 | grep -E "GpuJoin|Execution Time" | head -3
grep "GGQO_GJ flags" /home/xsy/pg.log | tail -2
grep "GPU code build error" /home/xsy/pg.log | tail -2
