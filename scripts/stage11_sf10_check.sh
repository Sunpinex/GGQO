#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch10 -X -A -t -c "SELECT relname, n_live_tup FROM pg_stat_user_tables ORDER BY n_live_tup DESC LIMIT 5;"
echo "-- counts --"
$PSQL -p 5433 -d tpch10 -X -A -t -c "SELECT count(*) FROM lineitem;"
