#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
cd /home/xsy/GGQO/pg-strom-master || exit 1
source /home/xsy/GGQO/env.sh
if ! make -C src CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDA_PATH=$PREFIX \
     CXXFLAGS="-O2 -fPIC -std=c++20 -fvisibility=hidden" \
     PG_CONFIG=$PREFIX/bin/pg_config -j32 > /tmp/build128d.log 2>&1; then
  echo "BUILD FAILED"; grep -E "sorry|error:|错误" /tmp/build128d.log | head -8; exit 1
fi
echo "build ok"
cp -f src/pg_strom.so $PREFIX/lib/pg_strom.so
cp -f src/*.cu src/*.h $PREFIX/share/pg_strom/
bash /home/xsy/GGQO/restart_db.sh
sleep 40
PSQL=$PREFIX/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
$PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "ERROR|Execution Time" | head -3
grep "GGQO_KFMT" /home/xsy/pg.log | tail -3
grep "GGQO_GJ flags" /home/xsy/pg.log | tail -2
