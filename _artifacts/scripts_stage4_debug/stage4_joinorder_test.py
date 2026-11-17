#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A+ 验证：pg_strom.join_order 是否在 GPU 连接开启时改变计划。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo2.config import load_env  # noqa: E402
from ggqo2.db import run_psql  # noqa: E402
from ggqo2.plan import summarize  # noqa: E402

SQL = Path("/home/xsy/GGQO/tpchgen/queries/tpch-05.sql").read_text(encoding="utf-8")


def run(env, prelude, sql, analyze):
    stmt = f"EXPLAIN ({'ANALYZE, ' if analyze else ''}FORMAT JSON) {sql}"
    res = run_psql(env, "tpch", prelude + [stmt], timeout_s=120)
    if res.rc != 0:
        return {"error": res.err.strip()[:120]}
    doc = json.loads(res.out)[0]
    s = summarize(doc["Plan"])
    return {"cost": doc["Plan"].get("Total Cost"), "ms": doc.get("Execution Time"),
            "plan": s["plan_sha256"][:12], "gpu": s["gpu_nodes"]}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = ["SET statement_timeout = '60s'"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()
    ]
    orders = {
        "forward": "1,2,3,4,5,6",
        "reversed": "6,5,4,3,2,1",
        "rotated": "2,3,4,5,6,1",
    }
    out = {"costs": {}, "native": run(env, base, SQL, analyze=True)}
    for name, order in orders.items():
        prelude = base + [f"SET pg_strom.join_order = '{order}'"]
        out["costs"][name] = run(env, prelude, SQL, analyze=False)
        print(name, out["costs"][name], flush=True)
    valid = {k: v for k, v in out["costs"].items() if "cost" in v}
    if valid:
        lo = min(valid, key=lambda k: valid[k]["cost"])
        hi = max(valid, key=lambda k: valid[k]["cost"])
        out["cheapest"] = lo
        out["costliest"] = hi
        out["cheapest_exec"] = run(env, base + [f"SET pg_strom.join_order = '{orders[lo]}'"], SQL, analyze=True)
        out["costliest_exec"] = run(env, base + [f"SET pg_strom.join_order = '{orders[hi]}'"], SQL, analyze=True)
        out["cost_amplification"] = round(valid[hi]["cost"] / valid[lo]["cost"], 3)
        out["time_amplification"] = round(out["costliest_exec"]["ms"] / out["cheapest_exec"]["ms"], 3)
    path = ROOT / "results/stage4" / "joinorder_test.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("summary", {k: out.get(k) for k in ("cheapest", "costliest", "cost_amplification", "time_amplification")})
    print("native", out["native"])
    print("written", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
