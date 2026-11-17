#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X -A -F',' -t -c "SELECT name, setting FROM pg_settings WHERE name LIKE 'pg_strom.%' ORDER BY name;"
