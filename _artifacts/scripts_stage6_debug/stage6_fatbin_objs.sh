#!/usr/bin/env bash
set -u
d=/home/xsy/GGQO/pgdata/.pgstrom_fatbin_build_8nYigz
ls -l "$d"/*.o 2>/dev/null | awk '{print $5, $9}'
echo "== non-empty logs =="
for f in "$d"/*.log; do
  [ -s "$f" ] && { echo "-- $f"; tail -3 "$f"; }
done
echo "== backups =="
find /home/xsy -maxdepth 5 -name "pg_strom.so*" 2>/dev/null | head -10
