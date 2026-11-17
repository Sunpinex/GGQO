#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X -Atc "show pg_strom.enabled; show pg_strom.enable_gpujoin;"
Q10="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
$PSQL -p 5433 -d tpch -X -c "EXPLAIN (COSTS) $Q10" >/dev/null 2>&1
echo "== q10 build logs =="
grep -E "build_ok|build_null|no_outer|required_outer" /home/xsy/pg.log | tail -6
