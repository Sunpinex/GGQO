#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
echo "== analyze =="
$PSQL -p 5433 -d job -X -c "ANALYZE;" 2>&1 | tail -3
echo "== stats =="
$PSQL -p 5433 -d job -X -A -t -c "SELECT relname, n_live_tup FROM pg_stat_user_tables ORDER BY n_live_tup DESC LIMIT 4;"
echo "== job-001 =="
head -20 /home/xsy/GGQO/job/queries/job-001.sql 2>/dev/null || ls /home/xsy/GGQO/job/queries | head -5
