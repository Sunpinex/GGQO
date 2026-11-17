#!/usr/bin/env bash
set -u
PSQL=/home/xsy/.conda/envs/ggqo/bin/psql
$PSQL -p 5433 -d tpch -Atc "show pg_strom.cuda_toolkit_basedir;"
cd /home/xsy/GGQO/pgdata || exit 1
d=$(ls -dt .pgstrom_fatbin_build_* | head -1)
echo "dir=$d"
ls "$d" | head -8
for f in "$d"/*.log; do
  if grep -qi "error\|Segmentation" "$f"; then echo "== $f =="; tail -8 "$f"; fi
done
