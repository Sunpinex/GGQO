#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
before=$(grep -c "GGQO_PINNED" /home/xsy/pg.log || true)
for th in 64MB 65MB 66MB 67MB 68MB 70MB; do
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.cpu_fallback='off';" \
    -c "SET pg_strom.pinned_inner_buffer_threshold='$th';" \
    -c "EXPLAIN (ANALYZE) $Q" >/dev/null 2>&1
  after=$(grep -c "GGQO_PINNED" /home/xsy/pg.log || true)
  if [ "$after" -gt "$before" ]; then trig=yes; else trig=no; fi
  echo "$th trigger=$trig"
  before=$after
done
