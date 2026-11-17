#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d postgres -X -Atc "select datname, pg_size_pretty(pg_database_size(datname)) from pg_database order by pg_database_size(datname) desc" | head -6
echo "== pgdata top =="
du -sh /home/xsy/GGQO/pgdata/* 2>/dev/null | sort -h | tail -6
