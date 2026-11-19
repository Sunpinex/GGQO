#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
cd /home/xsy/GGQO/pg-strom-master || exit 1
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage8_cardinality_patch.py .
source /home/xsy/GGQO/env.sh
make -C src CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDA_PATH=$PREFIX \
  CXXFLAGS="-O2 -fPIC -std=c++20 -fvisibility=hidden" \
  PG_CONFIG=$PREFIX/bin/pg_config -j32 > /tmp/card_build.log 2>&1 || { echo BUILD_FAIL; grep -E "error:" /tmp/card_build.log | head -8; exit 1; }
cp -f src/pg_strom.so $PREFIX/lib/pg_strom.so
bash /home/xsy/GGQO/restart_db_licensed.sh
sleep 50
PSQL=$PREFIX/bin/psql
$PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.cardinality_override='1=1000;1,2=5000';" \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "EXPLAIN (COSTS) SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey" | head -8
grep "GGQO_CARD" /home/xsy/pg.log | tail -3
