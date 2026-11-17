#!/usr/bin/env bash
set -u
export LD_LIBRARY_PATH=/home/xsy/GGQO/heterodb-extra/usr/lib64
/home/xsy/.conda/envs/ggqo/bin/python - <<'PY'
import ctypes
try:
    ctypes.CDLL("heterodb_extra.so")
    print("dlopen ok")
except OSError as e:
    print("dlopen failed:", e)
PY
