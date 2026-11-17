#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
echo "== job title count =="
$PSQL -p 5433 -d job -X -A -t -c "SELECT count(*) FROM title;" 2>&1 | head -3
echo "== tpcds tables =="
$PSQL -p 5433 -d tpcds -X -A -t -c "SELECT relname, n_live_tup FROM pg_stat_user_tables ORDER BY n_live_tup DESC LIMIT 5;" 2>&1 | head -8
echo "== tpcds query files =="
find /home/xsy/GGQO -maxdepth 4 -name 'query*.sql' 2>/dev/null | head -5
find /home/xsy/GGQO/tpcds-pg -maxdepth 3 -type d 2>/dev/null | head -8
