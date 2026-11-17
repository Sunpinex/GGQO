#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-03.sql 2>/dev/null || cat /home/xsy/GGQO/tpchgen/queries/tpch-3.sql | sed 's/;$//')"
for i in 1 2 3; do
  echo "== run $i =="
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.model_costs='on';" \
    -c "SET max_parallel_workers_per_gather=2;" \
    -c "EXPLAIN (ANALYZE) $Q" 2>&1 | grep -E "Execution Time|ERROR" | head -2
done
grep -E "CUDA_ERROR_INVALID_HANDLE|GGQO_MODEL join" /home/xsy/pg.log | tail -5
