#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
before=$(grep -c "GGQO_PINNED" /home/xsy/pg.log || true)
for th in 30MB 32MB 33MB 34MB 35MB 36MB 40MB; do
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.cpu_fallback='off';" \
    -c "SET pg_strom.pinned_inner_buffer_threshold='$th';" \
    -c "EXPLAIN (ANALYZE) $Q" >/dev/null 2>/tmp/th_err
  rc=$?
  after=$(grep -c "GGQO_PINNED" /home/xsy/pg.log || true)
  if [ "$after" -gt "$before" ]; then trig=yes; else trig=no; fi
  echo "$th rc=$rc trigger=$trig $(tail -1 /tmp/th_err 2>/dev/null | cut -c1-80)"
  before=$after
done
