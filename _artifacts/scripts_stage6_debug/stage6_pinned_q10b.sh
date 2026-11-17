#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
for th in 1MB 64MB; do
  echo "== q10 threshold $th =="
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.pinned_inner_buffer_threshold = '$th';" \
    -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "Execution Time|ERROR" | head -3
done
echo "== pinned log =="
grep "GGQO_PINNED" /home/xsy/pg.log | tail -6
/home/xsy/.conda/envs/ggqo/bin/pg_isready -h /tmp -p 5433
