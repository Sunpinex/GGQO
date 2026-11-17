#!/usr/bin/env bash
set -eu
cd /home/xsy/GGQO/pg-strom-master
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage6_gj_flags.py .
git add -A
git commit -q -m "stage6: log gpu join flags"
source /home/xsy/GGQO/env.sh
make -C src -j32 2>&1 | tail -2
make -C src install 2>&1 | tail -1
bash /home/xsy/GGQO/restart_db.sh
sleep 2
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
$PSQL -p 5433 -d tpch -X -c "EXPLAIN (ANALYZE) $Q" >/dev/null 2>&1
grep "GGQO_GJ flags" /home/xsy/pg.log | tail -3
