#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X <<'SQL'
DO $$
DECLARE
  exprs text;
BEGIN
  SELECT string_agg('((g * ' || i || ') % 1000)::bigint AS c' || i, ', ')
         INTO exprs
  FROM generate_series(1, 50) i;
  EXECUTE 'CREATE TABLE IF NOT EXISTS build_big AS SELECT g AS k, ' ||
          exprs || ' FROM generate_series(1, 15000000) g';
END $$;
ANALYZE build_big;
SQL
$PSQL -p 5433 -d tpch -Atc "select 'build_big', pg_size_pretty(pg_total_relation_size('build_big')), count(*) from build_big group by 1"
