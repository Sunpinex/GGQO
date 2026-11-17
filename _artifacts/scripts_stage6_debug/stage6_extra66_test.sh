#!/usr/bin/env bash
set -u
curl -sS -m 60 -L -o /tmp/heterodb-extra-66.deb \
  https://heterodb.github.io/swdc/deb/heterodb-extra_6.6-1_amd64.deb
ls -l /tmp/heterodb-extra-66.deb
mkdir -p /home/xsy/GGQO/heterodb-extra-66
dpkg-deb -x /tmp/heterodb-extra-66.deb /home/xsy/GGQO/heterodb-extra-66
find /home/xsy/GGQO/heterodb-extra-66 -name "*.so*" | head -3
export LD_LIBRARY_PATH=/home/xsy/GGQO/heterodb-extra-66/usr/lib64
/home/xsy/.conda/envs/ggqo/bin/python - <<'PY'
import ctypes
try:
    lib = ctypes.CDLL("heterodb_extra.so")
    print("dlopen ok")
    for sym in ("heterodb_validate_device", "heterodb_license_query"):
        try:
            getattr(lib, sym)
            print("symbol", sym, "ok")
        except AttributeError as e:
            print("symbol", sym, "missing", e)
except OSError as e:
    print("dlopen failed:", e)
PY
