#!/usr/bin/env bash
set -u
SHARE=/home/xsy/.conda/envs/ggqo/share/pg_strom/cuda_gpujoin.cu
echo "row branch count: $(grep -c 'kds_src->format == KDS_FORMAT_ROW' "$SHARE")"
sed -n '20,35p' "$SHARE"
echo "== enum =="
grep -n "KDS_FORMAT_" /home/xsy/GGQO/pg-strom-master/src/xpu_common.h | head -8
