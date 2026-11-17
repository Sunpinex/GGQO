#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
UP=/home/xsy/GGQO/pg-strom-upstream
cd "$UP" || exit 1
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage6_upstream_fix.py .
source /home/xsy/GGQO/env.sh
if ! make -C src CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDA_PATH=$PREFIX \
     CXXFLAGS="-O2 -fPIC -std=c++20 -fvisibility=hidden" \
     PG_CONFIG=$PREFIX/bin/pg_config -j32 > /tmp/upfix_build.log 2>&1; then
  echo "BUILD FAILED"; grep -E "error:|错误|sorry" /tmp/upfix_build.log | head -8; exit 1
fi
echo "build ok"
cp -a $PREFIX/lib/pg_strom.so /tmp/pg_strom_local.so
cp -a $PREFIX/share/pg_strom /tmp/pg_strom_share_local
cp -f src/pg_strom.so $PREFIX/lib/pg_strom.so
cp -f src/*.cu src/*.h $PREFIX/share/pg_strom/
bash /home/xsy/GGQO/restart_db.sh
sleep 60
PSQL=$PREFIX/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
echo "== upstream fix, pinned 1MB =="
$PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "ERROR|Execution Time" | head -3
grep -i "assert" /home/xsy/pg.log | tail -2
