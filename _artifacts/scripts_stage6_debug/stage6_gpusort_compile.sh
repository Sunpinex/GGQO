#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pgdata/.pgstrom_fatbin_build_PyaFRk || exit 1
timeout 300 /usr/local/cuda-11.8/bin/nvcc --maxrregcount=128 --source-in-ptx -lineinfo -I. \
  -I/home/xsy/.conda/envs/ggqo/include/server -DPG_VERSION_NUM=170011 \
  -DHAVE_FLOAT2 -DCUDA_MAXTHREADS_PER_BLOCK=512 -arch=native --threads 4 \
  --device-c -o /tmp/gpusort_test.o /home/xsy/.conda/envs/ggqo/share/pg_strom/cuda_gpusort.cu 2>&1 | tail -8
echo "rc=$?"
ls -l /tmp/gpusort_test.o 2>/dev/null || echo missing
