#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
cd /home/xsy/GGQO/pg-strom-master || exit 1
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage6_pin_scanpath.py .
source /home/xsy/GGQO/env.sh
make -C src CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDA_PATH=$PREFIX \
  CXXFLAGS="-O2 -fPIC -std=c++20 -fvisibility=hidden" \
  PG_CONFIG=$PREFIX/bin/pg_config -j32 > /tmp/pinscan_build.log 2>&1 || { echo BUILD_FAIL; grep -E "error:" /tmp/pinscan_build.log | head -8; exit 1; }
echo "build ok"
cp -f src/pg_strom.so $PREFIX/lib/pg_strom.so
bash /home/xsy/GGQO/restart_db.sh
sleep 40
PSQL=$PREFIX/bin/psql
expr="i.c1"
for n in $(seq 2 50); do expr="$expr+i.c$n"; done
Q="SELECT count(*), sum($expr) FROM outer_t o JOIN inner_t i ON o.k = i.k"
$PSQL -p 5433 -d tpch -X \
  -c "SET max_parallel_workers_per_gather=0;" \
  -c "SET pg_strom.force_device='gpu';" \
  -c "SET pg_strom.enable_gpupreagg='off';" \
  -c "SET pg_strom.cpu_fallback='off';" \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "SET pg_strom.pinned_inner_buffer_partition_size='1024MB';" \
  -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "ERROR|Execution Time|GpuJoin buffer" | head -4
grep "GGQO_PIN" /home/xsy/pg.log | tail -3
grep "GGQO_PINNED" /home/xsy/pg.log | tail -3 | sed 's/.*GGQO_PINNED/GGQO_PINNED/'
