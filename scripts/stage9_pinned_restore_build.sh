#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
cd /home/xsy/GGQO/pg-strom-master || exit 1
git show HEAD:src/gpu_service.c > /tmp/gpu_service_clean.c
cp -f /tmp/gpu_service_clean.c src/gpu_service.c
source /home/xsy/GGQO/env.sh
make -C src CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDA_PATH=$PREFIX \
  CXXFLAGS="-O2 -fPIC -std=c++20 -fvisibility=hidden" \
  PG_CONFIG=$PREFIX/bin/pg_config -j32 > /tmp/pinned_restore_build.log 2>&1 || { echo BUILD_FAIL; grep -E "error:" /tmp/pinned_restore_build.log | head -8; exit 1; }
cp -f src/pg_strom.so $PREFIX/lib/pg_strom.so
bash /home/xsy/GGQO/restart_db_licensed.sh
sleep 50
/home/xsy/.conda/envs/ggqo/bin/psql -p 5433 -d tpch -X -c "SELECT 1" >/dev/null
echo restore_ok
