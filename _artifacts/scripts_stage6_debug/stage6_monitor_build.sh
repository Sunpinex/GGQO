#!/usr/bin/env bash
set -u
for i in $(seq 1 90); do
  n=$(pgrep -c nvcc 2>/dev/null || true)
  d=$(ls -dt /home/xsy/GGQO/pgdata/.pgstrom_fatbin_build_* 2>/dev/null | head -1)
  f=0
  [ -n "$d" ] && f=$(ls "$d"/*.fatbin 2>/dev/null | wc -l)
  echo "iter=$i nvcc=$n fatbin=$f dir=$d"
  if [ "${n:-0}" -eq 0 ] && [ "${f:-0}" -gt 0 ]; then
    echo "BUILD_DONE"
    break
  fi
  sleep 20
done
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X -c "EXPLAIN (ANALYZE) SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey" 2>&1 | grep -E "GpuJoin|GpuScan|Execution Time" | head -5
grep "GGQO_GJ flags" /home/xsy/pg.log | tail -2
grep "GPU code build error" /home/xsy/pg.log | tail -2
