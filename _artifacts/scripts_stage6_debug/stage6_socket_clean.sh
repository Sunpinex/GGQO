#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pgdata || exit 1
echo "== stale sockets =="
ls -la .pg_strom* 2>/dev/null | head -10
rm -f -- .pg_strom*.gpuserv.sock 2>/dev/null
echo "== after cleanup =="
ls -la .pg_strom* 2>/dev/null | head -5 || echo none
bash /home/xsy/GGQO/restart_db.sh
sleep 3
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
$PSQL -p 5433 -d tpch -X -c "EXPLAIN (ANALYZE) $Q" 2>&1 | grep -E "GpuJoin|GpuScan|Execution Time" | head -5
grep "GGQO_GJ flags" /home/xsy/pg.log | tail -2
