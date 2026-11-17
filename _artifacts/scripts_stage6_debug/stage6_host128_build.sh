#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
cd /home/xsy/GGQO/pg-strom-master || exit 1
source /home/xsy/GGQO/env.sh
make -C src clean >/dev/null 2>&1 || true
if ! make -C src CC=gcc CXX=g++ CUDA_PATH=$PREFIX PG_CONFIG=$PREFIX/bin/pg_config -j32 > /tmp/build128.log 2>&1; then
  echo "BUILD FAILED"; tail -25 /tmp/build128.log; exit 1
fi
echo "build ok"
grep -m1 "cuda/include" /tmp/build128.log || true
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
