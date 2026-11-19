#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
cd /home/xsy/GGQO/pg-strom-master || exit 1
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage9_pinned_diag_patch.py .
source /home/xsy/GGQO/env.sh
make -C src CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDA_PATH=$PREFIX \
  CXXFLAGS="-O2 -fPIC -std=c++20 -fvisibility=hidden" \
  PG_CONFIG=$PREFIX/bin/pg_config -j32 > /tmp/pinned_diag_build.log 2>&1 || { echo BUILD_FAIL; grep -E "error:" /tmp/pinned_diag_build.log | head -8; exit 1; }
cp -f src/pg_strom.so $PREFIX/lib/pg_strom.so
bash /home/xsy/GGQO/restart_db_licensed.sh
sleep 50
/home/xsy/.conda/envs/ggqo/bin/psql -p 5433 -d tpch -X -c "SELECT 1" >/dev/null
echo restart_ok
