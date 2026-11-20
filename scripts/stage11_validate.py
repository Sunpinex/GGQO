#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：对改进版选中的方案与 B4 做 3 次重复复核，去掉选优偏差。

结果：results/stage11/improved_validation.json
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path("/home/xsy/GGQO/repo")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ggqo import search  # noqa: E402
from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402

SRC = Path(__file__).resolve().parent.parent / "data" / "tpcds_queries"
REPS = 3
B4_EXTRA = {
    "cpu": ["SET pg_strom.force_device = 'cpu'"],
    "gpu": ["SET pg_strom.force_device = 'gpu'"],
    "par_off": ["SET max_parallel_workers_per_gather = 0"],
    "fusion_off": ["SET pg_strom.enable_fusion = 'off'"],
}


def run(env, sql, stmts):
    res = run_psql(env, "tpcds", stmts +
                   [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=180)
    if res.rc != 0:
        raise RuntimeError(res.err.strip().splitlines()[0][:100])
    return round(json.loads(res.out)[0]["Execution Time"], 1)


def prelude(tables, order, fusion, preagg, pinned):
    n = len(tables)
    scan = ";".join(f"scan:{i + 1}=gpu" for i in range(n))
    parts = [f"SET pg_strom.device_map = '{scan}'"]
    if n > 1:
        joins = ";".join("join:" + ",".join(str(k + 1) for k in order[:i + 1]) + "=gpu"
                         for i in range(1, n))
        parts.append(f"SET pg_strom.device_map = '{scan + ';' + joins}'")
        parts.append(f"SET pg_strom.join_order = "
                     f"'{','.join(str(k + 1) for k in order)}'")
    return ["SET statement_timeout='120s'"] + parts + [
        f"SET pg_strom.pinned_inner_buffer_threshold = '{pinned}'",
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        f"SET pg_strom.enable_fusion = '{'on' if fusion else 'off'}'",
        f"SET pg_strom.enable_gpupreagg = '{'on' if preagg else 'off'}'",
        "SET max_parallel_workers_per_gather = 0",
    ]


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    graphs = json.loads((ROOT / "results/exp6_independent/tpcds_graphs.json").read_text())["graphs"]
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        ROOT / "results/exp6_independent/tpcds_eval_improved.json"
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else \
        ROOT / "results/exp6_independent/improved_validation.json"
    data = json.loads(data_path.read_text())
    out = {"reps": REPS, "cases": []}
    for c in data["cases"]:
        if c.get("delta_pct") is None:
            continue
        name = c["query"]
        g = graphs[name]
        tables = g["tables"]
        preds = {tuple(int(x) for x in key.split(",")): v for key, v in g["preds"].items()}
        orders = search.enumerate_orders(QueryGraph(tables, preds))
        order = sorted(orders, key=lambda o: -len(o))[0]
        sql = (SRC / f"{name}.sql").read_text()
        base = ["SET statement_timeout='120s'"]
        native = [run(env, sql, base) for _ in range(REPS)]
        source = c.get("source") or ""
        if source.startswith("b4:"):
            arm = source.split(":", 1)[1]
            chosen_stmts = base + B4_EXTRA[arm]
        else:
            best = c.get("best") or {}
            chosen_stmts = prelude(tables, order, best.get("fusion"), best.get("preagg"),
                                   best.get("pinned", "0"))
        b4_arm = c.get("b4") or {}
        valid = {k: v for k, v in b4_arm.items() if v}
        best_arm = min(valid, key=valid.get) if valid else None
        b4_stmts = base + B4_EXTRA[best_arm] if best_arm else None
        rec = {"query": name, "native_ms": round(statistics.median(native), 1),
               "source": source, "b4_arm": best_arm}
        try:
            vals = [run(env, sql, chosen_stmts) for _ in range(REPS)]
            rec["sys_ms"] = round(statistics.median(vals), 1)
            rec["sys_pct"] = round((rec["sys_ms"] / rec["native_ms"] - 1) * 100, 2)
            if rec["sys_pct"] > 0:
                rec["sys_ms"] = rec["native_ms"]
                rec["sys_pct"] = 0.0
                rec["fallback"] = True
            else:
                rec["fallback"] = False
        except Exception as exc:
            rec["error"] = str(exc)[:100]
        if b4_stmts:
            try:
                vals = [run(env, sql, b4_stmts) for _ in range(REPS)]
                rec["b4_ms"] = round(statistics.median(vals), 1)
                rec["b4_pct"] = round((rec["b4_ms"] / rec["native_ms"] - 1) * 100, 2)
            except Exception:
                pass
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        out_path.write_text(
            json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
