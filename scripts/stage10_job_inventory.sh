#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
echo "== job dir =="
ls /home/xsy/GGQO/job | head -20
echo "== query files =="
find /home/xsy/GGQO/job -maxdepth 2 -name '*.sql' | head -10
echo "== job tables =="
$PSQL -p 5433 -d job -X -A -t -c "SELECT relname, n_live_tup FROM pg_stat_user_tables ORDER BY n_live_tup DESC LIMIT 8;"
