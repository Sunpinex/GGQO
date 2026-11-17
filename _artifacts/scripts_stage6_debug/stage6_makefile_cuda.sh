#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pg-strom-master || exit 1
grep -n "cuda" Makefile.common 2>/dev/null | head -20
echo ===
grep -rn "CUDA_TOOLKIT_BASEDIR\|CUDA_HOME\|/usr/local/cuda" Makefile.common src/Makefile src/Makefile.cuda 2>/dev/null | head -20
echo ===
grep -n "install" Makefile.common | head -10
