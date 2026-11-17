#!/usr/bin/env bash
set -u
LD_LIBRARY_PATH=/home/xsy/GGQO/heterodb-extra/usr/lib64 \
  bash /home/xsy/GGQO/restart_db.sh
sleep 40
grep -i "heterodb" /home/xsy/pg.log | tail -8
grep -E "WAS NOT VALIDATED|PG-Strom: GPU[0-9]" /home/xsy/pg.log | tail -6
