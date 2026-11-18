#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
sed -E "s/\+ ([0-9]+) days/\+ interval '\1 days'/g; s/- ([0-9]+) days/- interval '\1 days'/g" \
  /tmp/tpcds_queries/query12.sql | sed 's/;[[:space:]]*$//' > /tmp/tpcds_queries/query12_pg.sql
Q="$(cat /tmp/tpcds_queries/query12_pg.sql)"
$PSQL -p 5433 -d tpcds -X -c "EXPLAIN $Q" 2>&1 | tail -4
