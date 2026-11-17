#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
cd /home/xsy/GGQO/pg-strom-master || exit 1
python3 /tmp/stage6_row_reconstruct.py . 2>/dev/null || /home/xsy/.conda/envs/ggqo/bin/python /tmp/stage6_row_reconstruct.py .
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage6_row_fix2.py .
git add -A && git commit -q -m "stage6: reapply row-format reconstruction (cuda 12.8)"
make -C src install 2>&1 | tail -2
bash /home/xsy/GGQO/restart_db.sh
sleep 30
PSQL=$PREFIX/bin/psql
$PSQL -p 5433 -d tpch -X -c "EXPLAIN (ANALYZE) SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey" 2>&1 | grep -E "GpuJoin|Execution Time" | head -3
grep "GGQO_GJ flags" /home/xsy/pg.log | tail -2
