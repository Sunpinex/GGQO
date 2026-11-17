#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
cd /home/xsy/GGQO/pg-strom-master || exit 1
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage9_join_order_patch.py .
source /home/xsy/GGQO/env.sh
make -C src CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDA_PATH=$PREFIX \
  CXXFLAGS="-O2 -fPIC -std=c++20 -fvisibility=hidden" \
  PG_CONFIG=$PREFIX/bin/pg_config -j32 > /tmp/joinorder_build.log 2>&1 || { echo BUILD_FAIL; grep -E "error:" /tmp/joinorder_build.log | head -8; exit 1; }
cp -f src/pg_strom.so $PREFIX/lib/pg_strom.so
bash /home/xsy/GGQO/restart_db_licensed.sh
sleep 50
PSQL=$PREFIX/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-05.sql | sed 's/;$//')"
$PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.device_map='scan:1=gpu;scan:2=gpu;scan:3=cpu;scan:4=gpu;scan:5=gpu;scan:6=gpu;join:4,5=gpu;join:4,5,6=gpu;join:1,4,5,6=gpu;join:1,2,4,5,6=gpu;join:1,2,3,4,5,6=gpu';" \
  -c "SET pg_strom.join_order='4,5,6,1,2,3';" \
  -c "SET max_parallel_workers_per_gather=2;" \
  -c "SET enable_mergejoin='off';" -c "SET enable_nestloop='off';" \
  -c "EXPLAIN (COSTS) $Q" | grep -E "Gpu|Join|Seq Scan" | head -12
