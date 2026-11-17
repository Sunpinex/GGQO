#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pgdata || exit 1
d=$(ls -dt .pgstrom_fatbin_build_* | head -1)
cd "$d" || exit 1
for arch in sm_89 sm_90; do
  echo "== arch $arch =="
  /usr/local/cuda/bin/nvcc --maxrregcount=128 --source-in-ptx -lineinfo -I. \
    -I/home/xsy/.conda/envs/ggqo/include/server -DPG_VERSION_NUM=170011 \
    -DHAVE_FLOAT2 -DCUDA_MAXTHREADS_PER_BLOCK=512 -arch=$arch --threads 1 \
    --device-c -o /tmp/mis_$arch.o /home/xsy/.conda/envs/ggqo/share/pg_strom/xpu_misclib.cu 2>&1 | tail -3
  ls -l /tmp/mis_$arch.o 2>/dev/null || echo missing
done
