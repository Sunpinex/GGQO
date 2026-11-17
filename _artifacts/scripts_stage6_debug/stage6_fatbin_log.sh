#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/pgdata || exit 1
ls -dt .pgstrom_fatbin_build_* 2>/dev/null | head -3
d=$(ls -dt .pgstrom_fatbin_build_* 2>/dev/null | head -1)
if [ -n "$d" ]; then
  echo "== dir $d =="
  ls -la "$d" | head -10
  for f in "$d"/*.log "$d"/*.txt "$d"/*.err; do
    [ -f "$f" ] && { echo "== $f =="; tail -30 "$f"; }
  done
fi
