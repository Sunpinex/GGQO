#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 7：连接路径的代价注入一致性校验。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo2.config import load_env  # noqa: E402
from ggqo2.costmodel import join_ms  # noqa: E402
from ggqo2.db import run_psql  # noqa: E402

MS_PER_COST = 0.0037
SQL = ("SELECT count(*) FROM lineitem l JOIN orders o "
       "ON l.l_orderkey = o.o_orderkey")
PRELUDE = ["SET max_parallel_workers_per_gather = 0",
           "SET pg_strom.enable_gpupreagg = 'off'"]


def explain(env, guc: str | None):
    stmts = list(PRELUDE)
    if guc:
        stmts.append(f"SET pg_strom.cost_override = '{guc}'")
    stmts.append(f"EXPLAIN (FORMAT JSON) {SQL}")
    res = run_psql(env, "tpch", stmts, timeout_s=120)
    if res.rc != 0:
        raise RuntimeError(res.err[:200])
    return json.loads(res.out)[0]["Plan"]


def find_gpu(plan):
    if "GPU" in " ".join(k for k in plan if isinstance(k, str)):
        return plan
    for ch in plan.get("Plans", []):
        got = find_gpu(ch)
        if got:
            return got
    return None


def find_cpu_join(plan):
    if plan.get("Node Type") == "Hash Join":
        return plan
    for ch in plan.get("Plans", []):
        got = find_cpu_join(ch)
        if got:
            return got
    return None


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    rows_inner = int(run_psql(env, "tpch", ["SELECT count(*) FROM orders"]).out.strip())
    build_bytes = rows_inner * 32  # 键 8 字节加元组开销的保守估计
    model_ms = join_ms(build_bytes)
    model_cost = model_ms / MS_PER_COST

    base = explain(env, None)
    gpu = find_gpu(base)
    if gpu is None:
        print(json.dumps(base)[:800])
        raise SystemExit("no GPU join node")
    base_s, base_t = gpu["Startup Cost"], gpu["Total Cost"]

    ident = explain(env, f"join:1,2={base_s},{base_t}")
    ident_gpu = find_gpu(ident)
    ident_ok = (ident_gpu is not None and
                abs(ident_gpu["Total Cost"] - base_t) < 0.5 and
                abs(ident["Total Cost"] - base["Total Cost"]) < 0.5)

    model_plan = explain(env, f"join:1,2=0,{model_cost:.3f}")
    model_gpu = find_gpu(model_plan)
    model_ok = model_gpu is not None and abs(model_gpu["Total Cost"] - model_cost) < 1.0

    high_plan = explain(env, "join:1,2=0,1e12")
    high_cpu = find_cpu_join(high_plan)

    out = {
        "rows_inner": rows_inner,
        "build_bytes": build_bytes,
        "model_ms": round(model_ms, 3),
        "model_cost": round(model_cost, 3),
        "baseline": {"gpu_startup": base_s, "gpu_total": base_t,
                     "root_total": base["Total Cost"]},
        "identity": {"gpu_total": ident_gpu["Total Cost"] if ident_gpu else None,
                     "root_total": ident["Total Cost"], "ok": ident_ok},
        "model_write": {"gpu_total": model_gpu["Total Cost"] if model_gpu else None,
                        "root_total": model_plan["Total Cost"], "ok": model_ok},
        "high_write": {"chosen": high_plan["Node Type"],
                       "root_total": high_plan["Total Cost"],
                       "flipped_to_cpu": high_cpu is not None},
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    p = ROOT / "results/stage7"
    p.mkdir(parents=True, exist_ok=True)
    (p / "inject_join.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
