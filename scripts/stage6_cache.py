#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：缓存项标定。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

SQL = ("SELECT count(*), sum(o_totalprice) FROM cache_probe_big "
       "WHERE o_orderdate < DATE '1995-01-01'")
REPS = 3


def timed(env, prelude, sql):
    vals = []
    for _ in range(REPS):
        res = run_psql(env, "tpch", prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                       timeout_s=120)
        if res.rc != 0:
            return {"error": res.err.strip()[:120]}
        vals.append(json.loads(res.out)[0].get("Execution Time"))
    return {"ms": round(statistics.median(vals), 3)}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuned = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    base = ["SET statement_timeout = '120s'",
            "SET max_parallel_workers_per_gather = 0"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]
    run_psql(env, "tpch", ["INSERT INTO cache_probe_big SELECT * FROM orders LIMIT 1"])
    warm = timed(env, base, SQL)
    on = timed(env, base, SQL)
    off = timed(env, base + ["SET pg_strom.enable_gpucache = off"], SQL)
    factor = round(on["ms"] / off["ms"], 4) if on.get("ms") and off.get("ms") else None
    out = {"warm": warm, "cache_on": on, "cache_off": off, "factor": factor}
    p = ROOT / "results" / "exp2_cost_model" / "cache.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
