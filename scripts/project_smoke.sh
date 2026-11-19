#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/repo || exit 1
echo "== python imports and db =="
/home/xsy/.conda/envs/ggqo/bin/python - <<'PY'
import sys
sys.path.insert(0, "src")
from ggqo.config import load_env
from ggqo.db import run_psql
env = load_env("configs/server.yaml")
r = run_psql(env, "tpch", ["SELECT 1 AS ok", "SELECT count(*) FROM lineitem"])
print("rc=", r.rc)
print("out=", r.out.strip()[:120])
from ggqo.costmodel import scan_ms, join_ms, pinned_plan
print("scan cpu 1M=", round(scan_ms("cpu", 1_000_000), 2))
print("scan gpu 1M=", round(scan_ms("gpu", 1_000_000), 2))
print("join 64MiB=", round(join_ms(64 * 1024 * 1024), 2))
print("pinned 2GiB/1024/4=", pinned_plan(2 * 1024**3, 1, 1024, 4))
PY
echo "== scripts =="
ls scripts | grep -iE "smoke|verify" | head -10
