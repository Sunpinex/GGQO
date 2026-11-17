#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
cp -a /tmp/pg_strom_patched.so $PREFIX/lib/pg_strom.so
cp -a /tmp/pg_strom_share_patched/. $PREFIX/share/pg_strom/
bash /home/xsy/GGQO/restart_db.sh
sleep 45
PSQL=$PREFIX/bin/psql
$PSQL -p 5433 -d tpch -X -c "EXPLAIN (ANALYZE) SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey" 2>&1 | grep -E "GpuJoin|Execution Time|ERROR" | head -3
grep "GGQO_GJ flags" /home/xsy/pg.log | tail -1
