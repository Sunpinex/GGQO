#!/usr/bin/env bash
set -u
PREFIX=/home/xsy/.conda/envs/ggqo
cd /home/xsy/GGQO/pg-strom-master || exit 1
source /home/xsy/GGQO/env.sh
make -C src CC=gcc CXX=g++ CUDA_PATH=$PREFIX PG_CONFIG=$PREFIX/bin/pg_config -j32 2>&1 | tail -25
echo "make_rc=${PIPESTATUS[0]}"
ls -l src/pg_strom.so 2>/dev/null || echo no-so
