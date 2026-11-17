#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
cd /home/xsy/GGQO/pg-strom-master || exit 1
/home/xsy/.conda/envs/ggqo/bin/python /tmp/stage6_kfmt.py .
cp -f src/cuda_gpujoin.cu $PREFIX/share/pg_strom/cuda_gpujoin.cu
bash /home/xsy/GGQO/restart_db.sh
sleep 30
PSQL=$PREFIX/bin/psql
Q="$(cat /home/xsy/GGQO/tpchgen/queries/tpch-10.sql | sed 's/;$//')"
$PSQL -p 5433 -d tpch -X \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "EXPLAIN (ANALYZE, VERBOSE) $Q" 2>&1 | grep -E "ERROR|Execution Time" | head -3
echo "== kfmt =="
grep "GGQO_KFMT" /home/xsy/pg.log | tail -8
/home/xsy/.conda/envs/ggqo/bin/pg_isready -h /tmp -p 5433
