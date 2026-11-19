#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：子树代价只计一次的验证。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

SQL = Path("/home/xsy/GGQO/tpchgen/queries/tpch-06.sql").read_text(encoding="utf-8")


def plan_of(env, prelude):
    res = run_psql(env, "tpch", prelude + [f"EXPLAIN (COSTS, FORMAT JSON) {SQL}"])
    if res.rc != 0:
        return {"error": res.err.strip()[:120]}
    return json.loads(res.out)[0]["Plan"]


def preagg_cost(plan):
    stack = [plan]
    while stack:
        node = stack.pop()
        if node.get("Custom Plan Provider") == "GpuPreAgg":
            return node.get("Total Cost")
        stack.extend(node.get("Plans", []) or [])
    return None


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = ["SET max_parallel_workers_per_gather = 0"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]

    baseline = plan_of(env, base)
    child0 = preagg_cost(baseline)
    root0 = baseline.get("Total Cost")
    cases = {}
    for value in (100000, 50000):
        plan = plan_of(env, base + [f"SET pg_strom.cost_override = 'preagg:1=0,{value}'"])
        child = preagg_cost(plan)
        root = plan.get("Total Cost")
        cases[str(value)] = {
            "child_cost": child,
            "root_cost": root,
            "overhead": round(root - child, 4) if root is not None and child is not None else None,
        }

    out = {
        "baseline": {"child_cost": child0, "root_cost": root0,
                     "overhead": round(root0 - child0, 4) if root0 and child0 else None},
        "overrides": cases,
        "overhead_stable": (max(v["overhead"] for v in cases.values())
                            - min(v["overhead"] for v in cases.values())) <= 0.05,
    }
    p = ROOT / "results" / "stage5" / "accumulation.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
