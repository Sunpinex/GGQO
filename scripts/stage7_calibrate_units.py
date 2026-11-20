#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 7：毫秒与 PostgreSQL 代价单位的换算标定。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

TABLES = ["region", "nation", "supplier", "customer", "part", "partsupp", "orders", "lineitem"]


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    prelude = [
        "SET pg_strom.enabled = 'off'",
        "SET max_parallel_workers_per_gather = 0",
        "SET enable_indexscan = 'off'",
        "SET enable_bitmapscan = 'off'",
    ]
    rows = []
    for t in TABLES:
        sql = f"EXPLAIN (ANALYZE, FORMAT JSON) SELECT count(*) FROM {t}"
        res = run_psql(env, "tpch", prelude + [sql], timeout_s=120)
        if res.rc != 0:
            print("fail", t, res.err[:120])
            continue
        doc = json.loads(res.out)[0]
        plan = doc["Plan"]
        cost = plan["Total Cost"]
        ms = doc["Execution Time"]
        rows.append({"table": t, "cost": cost, "ms": ms,
                     "ms_per_cost": round(ms / cost, 6)})
    ks = [r["ms_per_cost"] for r in rows]
    out = {"rows": rows,
           "median_ms_per_cost": round(statistics.median(ks), 6),
           "mean_ms_per_cost": round(statistics.mean(ks), 6)}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    p = ROOT / "results" / "exp3_injection"
    p.mkdir(parents=True, exist_ok=True)
    (p / "units.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                  encoding="utf-8")
    print("written", p / "units.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
