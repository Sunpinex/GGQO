#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
cd /home/xsy/GGQO/pg-strom-master || exit 1
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage7_host_model.py .
source /home/xsy/GGQO/env.sh
make -C src CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDA_PATH=$PREFIX \
  CXXFLAGS="-O2 -fPIC -std=c++20 -fvisibility=hidden" \
  PG_CONFIG=$PREFIX/bin/pg_config -j32 > /tmp/modelcost_build.log 2>&1 || { echo BUILD_FAIL; grep -E "error:" /tmp/modelcost_build.log | head -8; exit 1; }
echo "build ok"
cp -f src/pg_strom.so $PREFIX/lib/pg_strom.so
cp -f src/*.cu src/*.h $PREFIX/share/pg_strom/
bash /home/xsy/GGQO/restart_db_licensed.sh
sleep 50
PSQL=$PREFIX/bin/psql
echo "== model costs on =="
$PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.model_costs='on';" \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.enable_gpupreagg='off';" \
  -c "EXPLAIN SELECT l_orderkey FROM lineitem WHERE l_quantity > 10" | head -6
grep "GGQO_MODEL" /home/xsy/pg.log | tail -3
