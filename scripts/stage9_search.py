#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：联合搜索、离散化与注入执行。"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo import search  # noqa: E402
from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.representation import QueryGraph, decode  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
GRAPHS = {
    3: (["customer", "orders", "lineitem"],
        {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey"}),
    5: (["customer", "orders", "lineitem", "supplier", "nation", "region"],
        {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey",
         (2, 3): "l_suppkey = s_suppkey", (0, 3): "c_nationkey = s_nationkey",
         (3, 4): "s_nationkey = n_nationkey", (4, 5): "n_regionkey = r_regionkey"}),
    10: (["customer", "orders", "lineitem", "nation"],
         {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey",
          (0, 3): "c_nationkey = n_nationkey"}),
}

spec = importlib.util.spec_from_file_location(
    "stage8_inject", Path(__file__).with_name("stage8_inject.py"))
inject_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inject_mod)


def qfile(q):
    for name in (f"tpch-{q}.sql", f"tpch-{q:02d}.sql"):
        if (QUERY_DIR / name).exists():
            return QUERY_DIR / name
    raise FileNotFoundError(q)


def table_rows(env, tables):
    return {t: int(run_psql(env, "tpch", [f"SELECT count(*) FROM {t}"]).out.strip())
            for t in tables}


def table_widths(env, tables):
    out = {}
    for t in tables:
        res = run_psql(env, "tpch",
                       ["SELECT coalesce(max(avg_width), 16) FROM pg_stats "
                        f"WHERE tablename = '{t}'"], timeout_s=60)
        out[t] = int(res.out.strip() or 16)
    return out


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    out = {"budget": 240, "restarts": 2, "cases": []}
    for q, (relations, preds) in GRAPHS.items():
        graph = QueryGraph(relations, preds)
        rows = table_rows(env, relations)
        widths = table_widths(env, relations)
        sql = qfile(q).read_text().strip().rstrip(";")

        native_times, native_plan = [], None
        for _ in range(2):
            res = run_psql(env, "tpch", base + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                           timeout_s=240)
            doc = json.loads(res.out)[0]
            native_times.append(doc["Execution Time"])
            native_plan = doc["Plan"]
        n0, h0, _ = result_digest(env, "tpch", sql, base)

        t0 = time.monotonic()
        result = search.search(graph, rows, widths, params,
                               budget=out["budget"], restarts=out["restarts"])
        search_ms = (time.monotonic() - t0) * 1000
        desc = result.descriptor
        order_idx = [graph.relations.index(r) for r in desc["order"]]
        gucs = inject_mod.gucs_for(desc, order_idx, graph)

        try:
            ver_plan = json.loads(run_psql(
                env, "tpch", base + gucs + [f"EXPLAIN (FORMAT JSON) {sql}"],
                timeout_s=120).out)[0]["Plan"]
            verification = inject_mod.verify(ver_plan, desc, graph)
            if not verification["matched"]:
                raise RuntimeError("plan-mismatch:" + ",".join(verification["mismatches"]))
            n1, h1, _res = result_digest(env, "tpch", sql, base + gucs)
            exec_times = []
            for _ in range(2):
                doc = json.loads(run_psql(env, "tpch", base + gucs +
                    [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240).out)[0]
                exec_times.append(doc["Execution Time"])
            exec_ms = round(statistics.median(exec_times), 1)
            equal = h0 == h1 and n0 == n1
            error = None
            fallback = False
        except Exception as exc:
            verification, equal, error, fallback = None, False, str(exc)[:160], True
            exec_ms = round(statistics.median(native_times), 1)

        ref = None
        if graph.n <= 4:
            ref_cost, ref_count, ref_desc = search.exhaustive(graph, rows, widths, params)
            ref = {"cost_ms": round(ref_cost, 2), "candidates": ref_count,
                   "best": ref_desc,
                   "regret": round(result.cost / ref_cost - 1, 4)}

        out["cases"].append({
            "query": q,
            "native_ms": round(statistics.median(native_times), 1),
            "native_digest": h0,
            "best_order": desc["order"],
            "best_devices": desc["devices"],
            "best_cache": bool(np.mean(result.solution.residency) > 0),
            "best_workers": (0, 2)[int(np.argmax(result.solution.parallel))],
            "search_cost_ms": round(result.cost, 2),
            "relaxed_cost_ms": round(result.relaxed_cost, 2),
            "relaxation_gap": round(result.relaxed_cost / result.cost - 1, 4),
            "search_ms": round(search_ms, 1),
            "stats": result.stats,
            "exec_ms": exec_ms,
            "delta_pct": round((exec_ms / statistics.median(native_times) - 1) * 100, 2)
            if exec_ms else None,
            "result_equal": equal,
            "verification": verification,
            "fallback": fallback,
            "error": error,
            "reference": ref,
        })
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    p = ROOT / "results/stage9"
    p.mkdir(parents=True, exist_ok=True)
    (p / "search_runs.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
