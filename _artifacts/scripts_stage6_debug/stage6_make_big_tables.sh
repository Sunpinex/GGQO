#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X <<'SQL'
DO $$
DECLARE
  cols text;
BEGIN
  SELECT string_agg('c' || i || ' bigint', ', ') INTO cols
  FROM generate_series(1, 50) i;
  EXECUTE 'CREATE TABLE IF NOT EXISTS inner_t (k int, ' || cols || ')';
END $$;

DO $$
DECLARE
  exprs text;
BEGIN
  SELECT string_agg('((g * ' || i || ') % 1000)::bigint', ', ') INTO exprs
  FROM generate_series(1, 50) i;
  EXECUTE 'INSERT INTO inner_t SELECT g, ' || exprs ||
          ' FROM generate_series(1, 3000000) g';
END $$;

CREATE TABLE IF NOT EXISTS outer_t AS
  SELECT 1 + (g % 3000000) AS k, repeat('z', 300) AS pad
  FROM generate_series(1, 6000000) g;
ANALYZE inner_t;
ANALYZE outer_t;
SQL
$PSQL -p 5433 -d tpch -Atc "select 'inner_t', pg_size_pretty(pg_total_relation_size('inner_t'))"
$PSQL -p 5433 -d tpch -Atc "select 'outer_t', pg_size_pretty(pg_total_relation_size('outer_t'))"
