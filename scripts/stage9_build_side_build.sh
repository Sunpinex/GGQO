#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
cd /home/xsy/GGQO/pg-strom-master || exit 1
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage9_build_side_patch.py .
source /home/xsy/GGQO/env.sh
make -C src CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDA_PATH=$PREFIX \
  CXXFLAGS="-O2 -fPIC -std=c++20 -fvisibility=hidden" \
  PG_CONFIG=$PREFIX/bin/pg_config -j32 > /tmp/build_side.log 2>&1 || { echo BUILD_FAIL; grep -E "error:" /tmp/build_side.log | head -8; exit 1; }
cp -f src/pg_strom.so $PREFIX/lib/pg_strom.so
bash /home/xsy/GGQO/restart_db_licensed.sh
sleep 50
PSQL=$PREFIX/bin/psql
Q="SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey"
for B in "" "1,2=1" "1,2=2"; do
  echo "== build='$B' =="
  if [ -z "$B" ]; then BD="SET pg_strom.join_build='';"; else BD="SET pg_strom.join_build='$B';"; fi
  $PSQL -p 5433 -d tpch -X \
    -c "SET pg_strom.device_map='scan:1=gpu;scan:2=gpu;join:1,2=gpu';" \
    -c "SET pg_strom.join_order='1,2';" \
    -c "$BD" \
    -c "SET pg_strom.enable_gpupreagg='off';" \
    -c "SET max_parallel_workers_per_gather=0;" \
    -c "EXPLAIN (ANALYZE) $Q" | grep -E "Custom Scan|Outer Hash|Inner Hash|Execution Time|Seq Scan" | head -6
done
