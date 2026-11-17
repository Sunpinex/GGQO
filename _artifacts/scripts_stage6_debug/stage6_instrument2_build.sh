#!/usr/bin/env bash
set -eu
cd /home/xsy/GGQO/pg-strom-master
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage6_instrument2.py .
git add -A
git commit -q -m "stage6: gpu mem info in misc.c with cudart link"
echo "COMMIT: $(git log -1 --format=%H)"
source /home/xsy/GGQO/env.sh
make -C src -j32 2>&1 | tail -6
make -C src install 2>&1 | tail -2
bash /home/xsy/GGQO/restart_db.sh
sleep 2
grep "PG-Strom version" /home/xsy/pg.log | tail -1
