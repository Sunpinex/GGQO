#!/usr/bin/env bash
set -u
P=/home/xsy/GGQO/pg-strom-master/src
U=/home/xsy/GGQO/pg-strom-upstream/src
echo "== gpu_service diff stat =="
diff -u "$P/gpu_service.c" "$U/gpu_service.c" | grep -E "^[+-]" | grep -vE "^(\+\+\+|---)" | wc -l
echo "== markers in project =="
grep -n "GGQO_\|KDS_FORMAT_HASH;$\|skip prefetch\|initialize hash slots" "$P/gpu_service.c" | head -20
echo "== kernel markers =="
grep -n "GGQO_KFMT\|KDS_FORMAT_ROW" "$P/cuda_gpujoin.cu" | head
echo "== join log count =="
grep -c "GGQO_GJ" "$P/gpu_join.c"
