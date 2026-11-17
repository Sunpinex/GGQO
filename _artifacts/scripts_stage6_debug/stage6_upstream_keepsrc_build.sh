#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
UP=/home/xsy/GGQO/pg-strom-upstream
cd "$UP" || exit 1
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage6_upstream_keepsrc.py .
source /home/xsy/GGQO/env.sh
make -C src CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDA_PATH=$PREFIX \
  CXXFLAGS="-O2 -fPIC -std=c++20 -fvisibility=hidden" \
  PG_CONFIG=$PREFIX/bin/pg_config -j32 > /tmp/keepsrc_build.log 2>&1 || { echo BUILD_FAIL; tail -5 /tmp/keepsrc_build.log; exit 1; }
cp -f src/pg_strom.so $PREFIX/lib/pg_strom.so
bash /home/xsy/GGQO/restart_db.sh
sleep 60
cd /home/xsy/GGQO/repo
/home/xsy/.conda/envs/ggqo/bin/python scripts/stage6_pinned_verify.py 2>&1 | head -40
grep "GGQO_KFMT" /home/xsy/pg.log | tail -4
