#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：固定结构，穷举设备、缓存与并行度并执行。"""
from __future__ import annotations

import importlib.util
import itertools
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
from ggqo.representation import QueryGraph  # noqa: E402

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


def valid_order(graph, order):
    seen = {order[0]}
    for v in order[1:]:
        if not any(graph.edge_pred(v, u) for u in seen):
            return False
        seen.add(v)
    return True


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    out = {"mode": "device-only-exhaustive", "cases": []}
    for q, (relations, preds) in GRAPHS.items():
        graph = QueryGraph(relations, preds)
        rows = {t: int(run_psql(env, "tpch", [f"SELECT count(*) FROM {t}"]).out.strip())
                for t in relations}
        widths = {}
        for t in relations:
            widths[t] = int(run_psql(env, "tpch",
                ["SELECT coalesce(max(avg_width), 16) FROM pg_stats "
                 f"WHERE tablename = '{t}'"]).out.strip() or 16)
        sql = qfile(q).read_text().strip().rstrip(";")

        times = []
        for _ in range(2):
            doc = json.loads(run_psql(env, "tpch",
                base + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240).out)[0]
            times.append(doc["Execution Time"])
        n0, h0, _ = result_digest(env, "tpch", sql, base)

        order = list(range(graph.n))
        t0 = time.monotonic()
        best = (float("inf"), None)
        count = 0
        for bits in itertools.product([0.0, 1.0], repeat=graph.n):
            for cache in (0.0, 1.0):
                for workers in (0, 2):
                    count += 1
                    cost = search.score_order(graph, order, np.array(bits), cache,
                                              workers, rows, widths, params)
                    if cost < best[0]:
                        best = (cost, {"devices": bits, "cache": bool(cache),
                                       "workers": workers})
        enum_ms = (time.monotonic() - t0) * 1000

        cost, choice = best
        desc = {
            "order": [graph.relations[i] for i in order],
            "devices": {graph.relations[i]: ("gpu" if choice["devices"][i] > 0.5 else "cpu")
                        for i in range(graph.n)},
            "workers": choice["workers"],
        }
        gucs = inject_mod.gucs_for(desc, order, graph)
        if not choice["cache"]:
            gucs = [g.replace("'on'", "'off'") if "enable_gpucache" in g else g for g in gucs]
        try:
            ver_plan = json.loads(run_psql(env, "tpch", base + gucs +
                [f"EXPLAIN (FORMAT JSON) {sql}"], timeout_s=120).out)[0]["Plan"]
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
            equal, fallback, error = (h0 == h1 and n0 == n1), False, None
        except Exception as exc:
            verification, equal, fallback = None, False, True
            exec_ms, error = round(statistics.median(times), 1), str(exc)[:160]

        scan_only = None
        try:
            scan_map = ";".join(f"scan:{i + 1}={desc['devices'][r]}"
                                for i, r in enumerate(graph.relations))
            scan_gucs = [f"SET pg_strom.device_map = '{scan_map}'",
                         f"SET max_parallel_workers_per_gather = {choice['workers']}",
                         f"SET pg_strom.enable_gpucache = '{'on' if choice['cache'] else 'off'}'",
                         "SET pg_strom.pinned_inner_buffer_threshold = '0'",
                         "SET enable_mergejoin = 'off'",
                         "SET enable_nestloop = 'off'"]
            plan2 = json.loads(run_psql(env, "tpch", base + scan_gucs +
                [f"EXPLAIN (FORMAT JSON) {sql}"], timeout_s=120).out)[0]["Plan"]
            verify2 = inject_mod.verify(plan2, desc, graph)
            if not verify2["matched"]:
                raise RuntimeError("scan-mismatch:" + ",".join(verify2["mismatches"]))
            n2, h2, _ = result_digest(env, "tpch", sql, base + scan_gucs)
            t2 = []
            for _ in range(2):
                doc = json.loads(run_psql(env, "tpch", base + scan_gucs +
                    [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240).out)[0]
                t2.append(doc["Execution Time"])
            ms2 = round(statistics.median(t2), 1)
            scan_only = {"exec_ms": ms2,
                         "delta_pct": round((ms2 / statistics.median(times) - 1) * 100, 2),
                         "result_equal": h0 == h2 and n0 == n2,
                         "verification": verify2,
                         "calibration_ratio": round(ms2 / cost, 2) if cost else None}
        except Exception as exc:
            scan_only = {"error": str(exc)[:160], "fallback": True}

        out["cases"].append({
            "query": q,
            "native_ms": round(statistics.median(times), 1),
            "candidates": count,
            "enum_ms": round(enum_ms, 2),
            "best_cost_ms": round(cost, 2),
            "best": {"order": desc["order"], "devices": desc["devices"],
                     "cache": choice["cache"], "workers": choice["workers"]},
            "exec_ms": exec_ms,
            "delta_pct": round((exec_ms / statistics.median(times) - 1) * 100, 2) if exec_ms else None,
            "calibration_ratio": round(exec_ms / cost, 2) if exec_ms and cost else None,
            "result_equal": equal,
            "verification": verification,
            "fallback": fallback,
            "error": error,
            "scan_only": scan_only,
        })
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    p = ROOT / "results/stage9"
    p.mkdir(parents=True, exist_ok=True)
    (p / "device_runs.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
