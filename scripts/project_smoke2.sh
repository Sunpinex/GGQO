#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/repo || exit 1
echo "== stage4 smoke =="
/home/xsy/.conda/envs/ggqo/bin/python scripts/stage4_smoke.py 2>&1 | tail -8
echo "== stage5 smoke =="
bash scripts/stage5_smoke_after_cleanup.sh 2>&1 | tail -12
echo "== repo file count =="
find . -type f -not -path "./results/*" -not -path "./.git/*" | wc -l
