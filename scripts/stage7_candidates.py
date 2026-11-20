#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 7：候选路径代价、适配层等价性与设备/结构耗时归因。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.costmodel import MS_PER_COST, join_ms, scan_ms  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

SCAN_SQL = "SELECT l_orderkey FROM lineitem WHERE l_quantity > 10"
JOIN_SQL = ("SELECT count(*) FROM lineitem l JOIN orders o "
            "ON l.l_orderkey = o.o_orderkey")


def explain(env, sql, stmts, analyze=False):
    kind = "ANALYZE, FORMAT JSON" if analyze else "FORMAT JSON"
    res = run_psql(env, "tpch", list(stmts) + [f"EXPLAIN ({kind}) {sql}"], timeout_s=240)
    if res.rc != 0:
        raise RuntimeError(res.err[:160])
    return json.loads(res.out)[0]


def gpu_node(plan):
    if "GPU" in " ".join(k for k in plan if isinstance(k, str)):
        return plan
    for ch in plan.get("Plans", []):
        got = gpu_node(ch)
        if got:
            return got
    return None


def ms(env, sql, stmts, reps=3):
    vals = []
    for _ in range(reps):
        vals.append(explain(env, sql, stmts, analyze=True)["Execution Time"])
    return round(statistics.median(vals), 1)


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    base = base + ["SET max_parallel_workers_per_gather = 0",
                   "SET pg_strom.enable_gpupreagg = 'off'"]
    cpu = base + ["SET pg_strom.enabled = 'off'"]
    model = base + ["SET pg_strom.model_costs = 'on'"]

    rows_l = int(run_psql(env, "tpch", ["SELECT count(*) FROM lineitem"]).out.strip())
    rows_o = int(run_psql(env, "tpch", ["SELECT count(*) FROM orders"]).out.strip())
    scan_cost_model = scan_ms("gpu", rows_l) / MS_PER_COST
    join_cost_model = join_ms(rows_o * 32) / MS_PER_COST

    out = {"scan": {}, "join": {}}

    native_scan = explain(env, SCAN_SQL, base)["Plan"]
    model_scan = explain(env, SCAN_SQL, model)["Plan"]
    model_scan_cost = gpu_node(model_scan)["Total Cost"]
    ident_scan = explain(env, SCAN_SQL, base +
                         [f"SET pg_strom.cost_override = 'scan:1=0,{model_scan_cost:.3f}'"])["Plan"]
    out["scan"] = {
        "native_gpu_cost": gpu_node(native_scan)["Total Cost"],
        "model_gpu_cost": gpu_node(model_scan)["Total Cost"],
        "formula_cost": round(scan_cost_model, 2),
        "override_gpu_cost": gpu_node(ident_scan)["Total Cost"],
        "cpu_root_cost": explain(env, SCAN_SQL, cpu)["Plan"]["Total Cost"],
        "gpu_ms": ms(env, SCAN_SQL, base),
        "cpu_ms": ms(env, SCAN_SQL, cpu),
    }

    native_join = explain(env, JOIN_SQL, base)["Plan"]
    model_join = explain(env, JOIN_SQL, model)["Plan"]
    model_join_cost = gpu_node(model_join)["Total Cost"]
    ident_join = explain(env, JOIN_SQL, base +
                         [f"SET pg_strom.cost_override = 'join:1,2=0,{model_join_cost:.3f}'"])["Plan"]
    out["join"] = {
        "native_gpu_cost": gpu_node(native_join)["Total Cost"],
        "model_gpu_cost": gpu_node(model_join)["Total Cost"],
        "formula_cost": round(join_cost_model, 2),
        "override_gpu_cost": gpu_node(ident_join)["Total Cost"],
        "cpu_root_cost": explain(env, JOIN_SQL, cpu)["Plan"]["Total Cost"],
        "gpu_ms": ms(env, JOIN_SQL, base),
        "cpu_ms": ms(env, JOIN_SQL, cpu),
    }

    print(json.dumps(out, ensure_ascii=False, indent=1))
    p = ROOT / "results/exp3_injection"
    p.mkdir(parents=True, exist_ok=True)
    (p / "candidates.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                       encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
