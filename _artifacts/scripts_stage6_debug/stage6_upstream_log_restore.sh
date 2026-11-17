#!/usr/bin/env bash
set -u
grep -i "assert" /home/xsy/pg.log | tail -4
/home/xsy/.conda/envs/ggqo/bin/pg_isready -h /tmp -p 5433
PREFIX=/home/xsy/.conda/envs/ggqo
cp -a /tmp/pg_strom_patched2.so $PREFIX/lib/pg_strom.so
cp -a /tmp/pg_strom_share_patched2/. $PREFIX/share/pg_strom/
bash /home/xsy/GGQO/restart_db.sh
sleep 45
$PREFIX/bin/psql -p 5433 -d tpch -X -c "EXPLAIN (ANALYZE) SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey" 2>&1 | grep -E "GpuJoin|Execution Time|ERROR" | head -3
