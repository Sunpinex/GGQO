#!/usr/bin/env bash
set -eu
cd /home/xsy/GGQO/pg-strom-master
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage6_row_fix2.py .
git add -A
git commit -q -m "stage6: fix row reconstruction t_len offsets"
source /home/xsy/GGQO/env.sh
make -C src -j32 2>&1 | tail -3
make -C src install 2>&1 | tail -1
bash /home/xsy/GGQO/restart_db.sh
sleep 3
grep "PG-Strom version" /home/xsy/pg.log | tail -1
grep -E "GPU code build error|PG-Strom GPU Service" /home/xsy/pg.log | tail -3
