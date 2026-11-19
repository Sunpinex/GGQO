#!/usr/bin/env bash
set -u
F=/home/xsy/GGQO/pg-strom-master/src/gpu_service.c
grep -n "__getGpuQueryBuffer" "$F" | head -8
