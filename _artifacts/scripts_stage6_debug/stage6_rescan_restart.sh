#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d postgres -c "ALTER SYSTEM SET pg_strom.cuda_stack_limit = 64;"
bash /home/xsy/GGQO/restart_db_licensed.sh
sleep 50
echo "== license =="
grep "HeteroDB Extra module loaded" /home/xsy/pg.log | tail -1
grep -c "PG-Strom: GPU" /home/xsy/pg.log
echo "== rescan test =="
bash /tmp/stage6_rescan_test2.sh
