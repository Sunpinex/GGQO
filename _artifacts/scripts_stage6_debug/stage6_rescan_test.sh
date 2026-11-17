#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
# 增加 150 个 bigint 列，常量默认值不重写表
{
  echo "ALTER TABLE inner_t"
  first=1
  for n in $(seq 51 200); do
    [ $first -eq 1 ] || echo ","
    first=0
    printf "  ADD COLUMN IF NOT EXISTS c%d bigint DEFAULT 0" "$n"
  done
  echo ";"
  echo "ANALYZE inner_t;"
} > /tmp/alter_inner.sql
$PSQL -p 5433 -d tpch -X -f /tmp/alter_inner.sql >/dev/null
expr="i.c1"
for n in $(seq 2 200); do expr="$expr+i.c$n"; done
Q="SELECT count(*), sum($expr) FROM outer_t o JOIN inner_t i ON o.k = i.k"
echo "== non-pinned =="
/usr/bin/time -f "wall=%e" $PSQL -p 5433 -d tpch -X -Atc "$Q" 2>&1 | tail -2
echo "== pinned single (2048MB) =="
/usr/bin/time -f "wall=%e" $PSQL -p 5433 -d tpch -X \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.cpu_fallback='off';" \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "SET pg_strom.pinned_inner_buffer_partition_size='2048MB';" \
  -Atc "$Q" 2>&1 | tail -2
grep "GGQO_PINNED" /home/xsy/pg.log | tail -1 | sed 's/.*GGQO_PINNED/GGQO_PINNED/'
echo "== pinned multi (1024MB) =="
/usr/bin/time -f "wall=%e" $PSQL -p 5433 -d tpch -X \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.cpu_fallback='off';" \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "SET pg_strom.pinned_inner_buffer_partition_size='1024MB';" \
  -Atc "$Q" 2>&1 | tail -6
grep "GGQO_PINNED" /home/xsy/pg.log | tail -1 | sed 's/.*GGQO_PINNED/GGQO_PINNED/'
