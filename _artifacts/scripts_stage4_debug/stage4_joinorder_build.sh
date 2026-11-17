#!/usr/bin/env bash
set -eu
cd /home/xsy/GGQO/pg-strom-master
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage4_joinorder_patch.py .
git add -A
git commit -q -m "stage4: enforce pg_strom.join_order for GPU join paths"
echo "COMMIT: $(git log -1 --format=%H)"
source /home/xsy/GGQO/env.sh
cd src
make -j32 2>&1 | tail -6
make install 2>&1 | tail -3
bash /home/xsy/GGQO/restart_db.sh
sleep 2
grep "PG-Strom version" /home/xsy/pg.log | tail -1
