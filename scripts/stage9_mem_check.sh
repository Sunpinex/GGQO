#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X -c "SELECT proname FROM pg_proc WHERE proname ILIKE '%memory%' OR proname ILIKE '%gpu%' ORDER BY 1;" | head -25
