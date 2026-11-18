#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
echo "store_sales:"
$PSQL -p 5433 -d tpcds -X -A -t -c "SELECT count(*) FROM store_sales;"
echo "tables:"
$PSQL -p 5433 -d tpcds -X -A -t -c "SELECT count(*) FROM pg_stat_user_tables;"
