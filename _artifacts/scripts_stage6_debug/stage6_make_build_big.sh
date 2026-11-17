#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X <<'SQL'
DO $$
DECLARE
  exprs text;
BEGIN
  SELECT string_agg('((g * ' || i || ') % 1000)::bigint', ', ') INTO exprs
  FROM generate_series(1, 50) i;
  EXECUTE 'CREATE TABLE IF NOT EXISTS build_big AS SELECT g AS k, ' ||
          exprs || ' FROM generate_series(1, 15000000) g';
END $$;
CREATE TABLE IF NOT EXISTS outer_big AS
  SELECT 1 + (g % 15000000) AS k FROM generate_series(1, 30000000) g;
ANALYZE build_big;
ANALYZE outer_big;
SQL
$PSQL -p 5433 -d tpch -Atc "select 'build_big', pg_size_pretty(pg_total_relation_size('build_big'))"
$PSQL -p 5433 -d tpch -Atc "select 'outer_big', pg_size_pretty(pg_total_relation_size('outer_big'))"
