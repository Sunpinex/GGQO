#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(sed 's/;[[:space:]]*$//' /tmp/tpcds_queries/query12.sql)"
$PSQL -p 5433 -d tpcds -X -c "EXPLAIN $Q" 2>&1 | tail -3
