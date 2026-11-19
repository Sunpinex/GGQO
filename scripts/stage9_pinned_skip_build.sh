#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
cd /home/xsy/GGQO/pg-strom-master || exit 1
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage9_pinned_skip_patch.py .
source /home/xsy/GGQO/env.sh
make -C src CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDA_PATH=$PREFIX \
  CXXFLAGS="-O2 -fPIC -std=c++20 -fvisibility=hidden" \
  PG_CONFIG=$PREFIX/bin/pg_config -j32 > /tmp/pinned_skip_build.log 2>&1 || { echo BUILD_FAIL; grep -E "error:" /tmp/pinned_skip_build.log | head -8; exit 1; }
cp -f src/pg_strom.so $PREFIX/lib/pg_strom.so
bash /home/xsy/GGQO/restart_db_licensed.sh
sleep 50
PSQL=$PREFIX/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
$PSQL -p 5433 -d tpch -X \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.pinned_inner_buffer_threshold='2MB';" \
  -c "EXPLAIN (ANALYZE) $Q" >/tmp/pin_skip.out 2>/tmp/pin_skip.err || true
head -2 /tmp/pin_skip.err
grep "Execution Time" /tmp/pin_skip.out | head -1
grep "GGQO_PIN_SKIP" /home/xsy/pg.log | tail -2
