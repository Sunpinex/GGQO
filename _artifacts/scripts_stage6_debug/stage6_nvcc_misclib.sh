#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pgdata || exit 1
d=$(ls -dt .pgstrom_fatbin_build_* | head -1)
cd "$d" || exit 1
echo "== threads 1 =="
/usr/local/cuda/bin/nvcc --maxrregcount=128 --source-in-ptx -lineinfo -I. \
  -I/home/xsy/.conda/envs/ggqo/include/server -DPG_VERSION_NUM=170011 \
  -DHAVE_FLOAT2 -DCUDA_MAXTHREADS_PER_BLOCK=512 -arch=native --threads 1 \
  --device-c -o /tmp/mis1.o /home/xsy/.conda/envs/ggqo/share/pg_strom/xpu_misclib.cu 2>&1 | tail -5
echo "rc=$?"
ls -l /tmp/mis1.o 2>/dev/null
