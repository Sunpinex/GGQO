#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
UP=/home/xsy/GGQO/pg-strom-upstream
cd "$UP" || exit 1
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage6_uphead_fix.py .
source /home/xsy/GGQO/env.sh
make -C src CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDA_PATH=$PREFIX \
  CXXFLAGS="-O2 -fPIC -std=c++20 -fvisibility=hidden" \
  PG_CONFIG=$PREFIX/bin/pg_config -j32 > /tmp/uphead2_build.log 2>&1 || { echo BUILD_FAIL; grep -E "error:" /tmp/uphead2_build.log | head -5; exit 1; }
cp -f src/pg_strom.so $PREFIX/lib/pg_strom.so
bash /home/xsy/GGQO/restart_db.sh
sleep 60
PSQL=$PREFIX/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
$PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "ERROR|Execution Time" | head -3
grep "GGQO_HEAD" /home/xsy/pg.log | tail -6
grep "GGQO_KFMT" /home/xsy/pg.log | tail -6
