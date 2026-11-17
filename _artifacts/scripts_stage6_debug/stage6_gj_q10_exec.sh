#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q10="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
$PSQL -p 5433 -d tpch -X -c "EXPLAIN (ANALYZE, COSTS) $Q10" >/dev/null 2>&1
echo "== logs =="
grep -E "GGQO_GJ" /home/xsy/pg.log | tail -8
