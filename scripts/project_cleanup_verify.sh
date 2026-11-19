#!/usr/bin/env bash
set -u
cd /home/xsy/GGQO/repo || exit 1
echo "== db/module =="
/home/xsy/.conda/envs/ggqo/bin/python - <<'PY'
import sys
sys.path.insert(0, "src")
from ggqo.config import load_env
from ggqo.db import run_psql
env = load_env("configs/server.yaml")
r = run_psql(env, "tpch", ["SELECT count(*) FROM lineitem"])
print("rc=", r.rc, "out=", r.out.strip())
PY
echo "== stage5 smoke =="
bash scripts/stage5_smoke_after_cleanup.sh 2>&1 | tail -6
echo "== gpu/license =="
/home/xsy/.conda/envs/ggqo/bin/psql -p 5433 -d tpch -X -Atc "show pg_strom.enabled" 2>/dev/null
grep "HeteroDB Extra module loaded" /home/xsy/pg.log | tail -1 | cut -c1-120
echo "== sizes =="
du -sh /home/xsy/GGQO/pgdata /home/xsy/GGQO/repo /home/xsy/GGQO/pg-strom-master 2>/dev/null
