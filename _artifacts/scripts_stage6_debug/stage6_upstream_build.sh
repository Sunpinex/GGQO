#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
UP=/home/xsy/GGQO/pg-strom-upstream
mkdir -p "$UP"
curl -sS -m 120 -L -o /tmp/pgstrom-master.tar.gz \
  https://github.com/heterodb/pg-strom/archive/refs/heads/master.tar.gz
ls -l /tmp/pgstrom-master.tar.gz
tar -xzf /tmp/pgstrom-master.tar.gz -C "$UP" --strip-components=1
cd "$UP" || exit 1
source /home/xsy/GGQO/env.sh
if ! make -C src CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDA_PATH=$PREFIX \
     CXXFLAGS="-O2 -fPIC -std=c++20 -fvisibility=hidden" \
     PG_CONFIG=$PREFIX/bin/pg_config -j32 > /tmp/upstream_build.log 2>&1; then
  echo "UPSTREAM BUILD FAILED"; grep -E "error:|错误|sorry" /tmp/upstream_build.log | head -8; exit 1
fi
echo "upstream build ok"
grep -c "kds_src->format == KDS_FORMAT_ROW" src/cuda_gpujoin.cu || true
cp -a $PREFIX/lib/pg_strom.so /tmp/pg_strom_patched2.so
cp -a $PREFIX/share/pg_strom /tmp/pg_strom_share_patched2
cp -f src/pg_strom.so $PREFIX/lib/pg_strom.so
cp -f src/*.cu src/*.h $PREFIX/share/pg_strom/
bash /home/xsy/GGQO/restart_db.sh
sleep 60
PSQL=$PREFIX/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
echo "== upstream, pinned 1MB =="
$PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "ERROR|Execution Time" | head -3
grep -i "assert" /home/xsy/pg.log | tail -2
