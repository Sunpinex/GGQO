#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpcds -X -A -t -c "SELECT 1;" 2>&1 | head -2
for q in query36 query86; do
  cp /tmp/tpcds_queries/$q.sql /tmp/tpcds_queries/$q.sql.bak
  sed -i 's/lochierarchy = 0/(grouping(i_category)+grouping(i_class)) = 0/g' /tmp/tpcds_queries/$q.sql
  echo "== $q patched =="
  grep -c "grouping(i_category)+grouping(i_class)) = 0" /tmp/tpcds_queries/$q.sql
done
