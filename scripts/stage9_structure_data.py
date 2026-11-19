#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：结构排序补测（每查询 5 个合法顺序，稳态三次）。"""
from __future__ import annotations

import importlib.util
import json
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo import search  # noqa: E402
from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402
from ggqo.search import enumerate_orders  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
CASES = {
    3: (["customer", "orders", "lineitem"],
        {(0, 1): "k", (1, 2): "k"}),
    5: (["customer", "orders", "lineitem", "supplier", "nation", "region"],
        {(0, 1): "k", (1, 2): "k", (2, 3): "k", (0, 3): "k", (3, 4): "k", (4, 5): "k"}),
    10: (["customer", "orders", "lineitem", "nation"],
         {(0, 1): "k", (1, 2): "k", (0, 3): "k"}),
    19: (["part", "lineitem"], {(0, 1): "k"}),
}


def prelude(base, tables, order, timeout_ms):
    scan = ";".join(f"scan:{i + 1}=gpu" for i in range(len(tables)))
    joins = ";".join("join:" + ",".join(str(k + 1) for k in order[:i + 1]) + "=gpu"
                     for i in range(1, len(order)))
    return base + [
        f"SET pg_strom.device_map = '{scan + ';' + joins}'",
        f"SET pg_strom.join_order = '{','.join(str(k + 1) for k in order)}'",
        "SET pg_strom.pinned_inner_buffer_threshold = '0'",
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        "SET pg_strom.enable_gpucache = 'on'",
        "SET pg_strom.enable_gpupreagg = 'off'",
        "SET max_parallel_workers_per_gather = 2",
        f"SET statement_timeout = '{timeout_ms}ms'",
    ]


def run_once(env, sql, stmts):
    res = run_psql(env, "tpch", stmts +
                   [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=120)
    if res.rc != 0:
        raise RuntimeError(res.err.strip()[:120])
    return json.loads(res.out)[0]["Execution Time"]


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    rng = random.Random(7)
    out = {"orders_per_query": 8, "cases": []}
    for q, (tables, preds) in CASES.items():
        graph = QueryGraph(tables, preds)
        rows = {t: int(run_psql(env, "tpch", [f"SELECT count(*) FROM {t}"]).out.strip())
                for t in tables}
        widths = {}
        for t in tables:
            widths[t] = int(run_psql(env, "tpch",
                ["SELECT coalesce(max(avg_width), 16) FROM pg_stats "
                 f"WHERE tablename = '{t}'"]).out.strip() or 16)
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")

        native = []
        for _ in range(3):
            native.append(run_once(env, sql, base + ["SET statement_timeout = '0'"]))
        native_warm = round(statistics.median(native), 1)
        timeout_ms = max(500, int(native_warm * 2))

        legal = enumerate_orders(graph)
        ascending = list(range(len(tables)))
        picks = [ascending]
        reversed_order = list(reversed(ascending))
        if reversed_order in legal:
            picks.append(reversed_order)
        pool = [o for o in legal if o not in picks]
        rng.shuffle(pool)
        picks += pool[:max(0, 8 - len(picks))]

        cases = []
        for order in picks:
            stmts = prelude(base, tables, order, timeout_ms)
            try:
                run_once(env, sql, stmts)  # warmup
                vals = [run_once(env, sql, stmts) for _ in range(3)]
                ms = round(statistics.median(vals), 1)
                err = None
            except Exception as exc:
                ms, err = None, str(exc)[:100]
            b = search.score_breakdown(
                graph, order, np.ones(len(tables)), 1.0, 2, rows, widths, params)
            cases.append({"order": [tables[i] for i in order],
                          "order_idx": order, "ms": ms, "error": err,
                          "cost": round(b["cost"], 2),
                          "probe_rows": round(b["probe_rows"], 1),
                          "max_inter": round(b["max_inter"], 1),
                          "sum_inter": round(b["sum_inter"], 1),
                          "final_rows": round(b["final_rows"], 1)})
        out["cases"].append({"query": q, "native_warm": native_warm,
                             "timeout_ms": timeout_ms, "orders": cases})
        print(json.dumps({"query": q, "native": native_warm,
                          "measured": [(c["order"], c["ms"]) for c in cases]},
                         ensure_ascii=False), flush=True)
    (ROOT / "results/stage9/structure_data.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
