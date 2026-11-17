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
  EXECUTE 'CREATE TABLE IF NOT EXISTS pin_dim AS SELECT g AS k, ' ||
          exprs || ' FROM generate_series(1, 3000000) g';
END $$;
ANALYZE pin_dim;
SQL
$PSQL -p 5433 -d tpch -Atc "select pg_size_pretty(pg_total_relation_size('pin_dim'))"
