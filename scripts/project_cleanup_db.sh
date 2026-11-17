#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X -v ON_ERROR_STOP=1 <<'SQL'
DROP TABLE IF EXISTS build_big, big_wide, outer_t, big_build, pin_dim, inner_t, outer_big CASCADE;
DROP TABLE IF EXISTS lineitem_ph_0, lineitem_ph_1, lineitem_ph_2, lineitem_ph_3, cache_probe_big CASCADE;
SQL
echo "== remaining top tables =="
$PSQL -p 5433 -d tpch -X -Atc "select relname || '|' || pg_size_pretty(pg_total_relation_size(c.oid)) from pg_class c join pg_namespace n on n.oid=c.relnamespace where c.relkind='r' and n.nspname='public' order by pg_total_relation_size(c.oid) desc limit 10"
echo "== db size =="
$PSQL -p 5433 -d tpch -X -Atc "select pg_size_pretty(pg_database_size('tpch'))"
/home/xsy/.conda/envs/ggqo/bin/pg_isready -h /tmp -p 5433
df -h /home/xsy | tail -1
