#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
before=$(grep -c "GGQO_PINNED" /home/xsy/pg.log || true)
/usr/bin/time -f "wall=%e" $PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.cpu_fallback='off';" \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "EXPLAIN (ANALYZE) $Q" >/dev/null 2>/tmp/q10err
cat /tmp/q10err | tail -2
after=$(grep -c "GGQO_PINNED" /home/xsy/pg.log || true)
echo "pinned_logs_delta=$((after-before))"
grep "GGQO_PINNED" /home/xsy/pg.log | tail -2 | sed 's/.*GGQO_PINNED/GGQO_PINNED/'
