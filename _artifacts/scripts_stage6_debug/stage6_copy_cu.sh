#!/usr/bin/env bash
set -u
SRC=/home/xsy/GGQO/pg-strom-master/src/cuda_gpujoin.cu
SHARE=/home/xsy/.conda/envs/ggqo/share/pg_strom/cuda_gpujoin.cu
echo "src branch: $(grep -c 'kds_src->format == KDS_FORMAT_ROW' "$SRC")"
echo "share branch: $(grep -c 'kds_src->format == KDS_FORMAT_ROW' "$SHARE")"
cp -f "$SRC" "$SHARE"
echo "after copy share: $(grep -c 'kds_src->format == KDS_FORMAT_ROW' "$SHARE")"
bash /home/xsy/GGQO/restart_db.sh
sleep 12
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -X -c "EXPLAIN (ANALYZE) SELECT count(*) FROM lineitem l JOIN orders o ON l.l_orderkey=o.o_orderkey" 2>&1 | grep -E "GpuJoin|GpuScan|Execution Time" | head -5
grep "GGQO_GJ flags" /home/xsy/pg.log | tail -2
