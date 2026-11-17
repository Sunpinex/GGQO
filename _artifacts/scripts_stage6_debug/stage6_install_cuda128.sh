#!/usr/bin/env bash
set -u
CONDA=/opt/miniconda3/bin/conda
"$CONDA" install -y -n ggqo -c nvidia cuda-nvcc=12.8 cuda-cudart-dev=12.8 cuda-driver-dev=12.8 2>&1 | tail -12
PREFIX=/home/xsy/.conda/envs/ggqo
echo "== nvcc =="
$PREFIX/bin/nvcc --version 2>&1 | tail -2
ls $PREFIX/include/cuda.h $PREFIX/include/cuda_runtime.h 2>&1 | head -3
