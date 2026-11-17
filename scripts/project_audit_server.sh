#!/usr/bin/env bash
set -u
echo "== repo git =="
cd /home/xsy/GGQO/repo 2>/dev/null && git status --short | head -20
echo "== pg-strom git =="
cd /home/xsy/GGQO/pg-strom-master 2>/dev/null && git status --short | head -10
echo "== db sizes =="
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X -Atc "select relname || '|' || pg_size_pretty(pg_total_relation_size(c.oid)) from pg_class c join pg_namespace n on n.oid=c.relnamespace where c.relkind='r' and n.nspname='public' order by pg_total_relation_size(c.oid) desc limit 15"
echo "== db ready =="
/home/xsy/.conda/envs/ggqo/bin/pg_isready -h /tmp -p 5433
grep "PG-Strom version" /home/xsy/pg.log | tail -1
grep "HeteroDB Extra module loaded" /home/xsy/pg.log | tail -1
