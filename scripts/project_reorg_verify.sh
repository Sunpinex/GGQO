#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/repo || exit 1
echo "== sizes =="
du -sh _artifacts docs results scripts 2>/dev/null
echo "== counts =="
echo "scripts=$(ls scripts | wc -l) docs=$(ls docs | wc -l) results=$(find results -maxdepth 2 -type f | wc -l)"
echo "== smoke =="
bash scripts/stage5_smoke_after_cleanup.sh 2>&1 | tail -6
