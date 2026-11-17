#!/usr/bin/env bash
set -u
ls -l /usr/local/cuda/lib64/libcudart.so* 2>/dev/null | head -3
echo "== makefile cudart =="
grep -rn "cudart" /home/xsy/GGQO/pg-strom-master/src/Makefile /home/xsy/GGQO/pg-strom-master/src/Makefile.global 2>/dev/null | head -5
echo "== cuda_common include =="
grep -n "cuda_runtime" /home/xsy/GGQO/pg-strom-master/src/cuda_common.h | head -3
echo "== nm =="
nm -D /home/xsy/.conda/envs/ggqo/lib/pg_strom.so 2>/dev/null | grep -c cudaMemGetInfo
