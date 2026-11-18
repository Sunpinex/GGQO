#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/tpcds-kit || exit 1
./tools/dsqgen -DIRECTORY /home/xsy/GGQO/tpcds-kit/query_templates -TEMPLATE query12.tpl \
  -DIALECT ansi -SCALE 1 -FILTER Y > /tmp/tpcds_queries/query12_ansi.sql 2>/tmp/dsq12a.log
head -3 /tmp/tpcds_queries/query12_ansi.sql
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpcds -X -c "EXPLAIN $(cat /tmp/tpcds_queries/query12_ansi.sql | sed 's/;$//')" 2>&1 | tail -3
