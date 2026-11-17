#!/usr/bin/env bash
set -u
/usr/local/cuda/bin/nvcc -O2 -o /tmp/stage6_bw /tmp/stage6_bandwidth.cu 2>&1 | tail -3
/tmp/stage6_bw
