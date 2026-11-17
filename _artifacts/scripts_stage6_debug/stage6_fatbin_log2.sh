#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pgdata || exit 1
d=$(ls -dt .pgstrom_fatbin_build_* 2>/dev/null | head -1)
echo "dir=$d"
ls -la "$d" | head -6
for f in "$d"/cuda_gpujoin.log "$d"/xpu_misclib.log; do
  [ -f "$f" ] && { echo "== $f =="; tail -20 "$f"; }
done
