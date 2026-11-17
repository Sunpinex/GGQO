#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
cd /home/xsy/GGQO/pg-strom-master || exit 1
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage6_hashslot_zero2.py .
source /home/xsy/GGQO/env.sh
make -C src CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDA_PATH=$PREFIX \
  CXXFLAGS="-O2 -fPIC -std=c++20 -fvisibility=hidden" \
  PG_CONFIG=$PREFIX/bin/pg_config -j32 > /tmp/build128i.log 2>&1 || { echo BUILD_FAIL; tail -5 /tmp/build128i.log; exit 1; }
cp -f src/pg_strom.so $PREFIX/lib/pg_strom.so
bash /home/xsy/GGQO/restart_db.sh
sleep 40
cd /home/xsy/GGQO/repo
/home/xsy/.conda/envs/ggqo/bin/python scripts/stage6_pinned_verify.py
