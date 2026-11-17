#!/usr/bin/env bash
set -u
echo "== nvcc =="
pgrep -af nvcc | head -5 || echo none
cd /home/xsy/GGQO/pgdata || exit 1
d=$(ls -dt .pgstrom_fatbin_build_* | head -1)
echo "dir=$d"
ls -l "$d"/*.o 2>/dev/null | wc -l
for f in "$d"/*.log; do
  [ -s "$f" ] || continue
  if grep -qiE "error|terminated|segmentation" "$f"; then echo "-- $f"; tail -4 "$f"; fi
done
