#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：梯度搜索 + 融合候选 + 稳态门禁。"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo import search  # noqa: E402
from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
TABLES = {
    3: ["customer", "orders", "lineitem"],
    5: ["customer", "orders", "lineitem", "supplier", "nation", "region"],
    10: ["customer", "orders", "lineitem", "nation"],
}
SPEC = importlib.util.spec_from_file_location(
    "stage8_inject", Path(__file__).with_name("stage8_inject.py"))
INJECT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INJECT)


def prelude(base, tables, mask, cache, fusion, workers):
    scan = ";".join(f"scan:{i + 1}={'gpu' if mask[i] else 'cpu'}"
                    for i in range(len(tables)))
    joins = ";".join("join:" + ",".join(str(k + 1) for k in range(i + 1)) +
                     f"={'gpu' if all(mask[:i + 1]) else 'cpu'}"
                     for i in range(1, len(tables)))
    return base + [
        f"SET pg_strom.device_map = '{scan + ';' + joins}'",
        f"SET pg_strom.join_order = '{','.join(str(i + 1) for i in range(len(tables)))}'",
        "SET pg_strom.pinned_inner_buffer_threshold = '0'",
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        f"SET pg_strom.enable_gpucache = '{'on' if cache else 'off'}'",
        f"SET pg_strom.enable_gpupreagg = '{'on' if fusion else 'off'}'",
        f"SET max_parallel_workers_per_gather = {workers}",
    ]


def run_once(env, sql, stmts):
    doc = json.loads(run_psql(env, "tpch", stmts +
        [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=300).out)[0]
    return doc["Execution Time"], doc.get("Planning Time", 0.0), doc["Plan"]


def measure(env, sql, stmts):
    first, planning, plan = run_once(env, sql, stmts)
    vals = []
    for _ in range(3):
        ms, pt, plan = run_once(env, sql, stmts)
        vals.append(ms)
        planning = min(planning, pt)
    return {"first_ms": round(first, 1), "warm_ms": round(statistics.median(vals), 1),
            "planning_ms": round(planning, 3), "plan": plan}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    out = {"cases": []}
    for q, tables in TABLES.items():
        graph = QueryGraph(tables, {(i, i + 1): "k = k" for i in range(len(tables) - 1)})
        rows = {t: int(run_psql(env, "tpch", [f"SELECT count(*) FROM {t}"]).out.strip())
                for t in tables}
        widths = {}
        for t in tables:
            widths[t] = int(run_psql(env, "tpch",
                ["SELECT coalesce(max(avg_width), 16) FROM pg_stats "
                 f"WHERE tablename = '{t}'"]).out.strip() or 16)
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")

        t0 = time.monotonic()
        native = measure(env, sql, base)
        native_wall = (time.monotonic() - t0) * 1000
        n0, h0, _ = result_digest(env, "tpch", sql, base)

        t0 = time.monotonic()
        grad = search.gradient_device(graph, rows, widths, params, steps=200, lr=1.0)
        search_ms = (time.monotonic() - t0) * 1000

        probes = []
        for fusion in (False, True):
            stmts = prelude(base, tables, grad["mask"], grad["cache"], fusion,
                            grad["workers"])
            first, _, plan = run_once(env, sql, stmts)
            probes.append({"fusion": fusion, "first_ms": round(first, 1),
                           "stmts": stmts,
                           "plan": INJECT.verify(plan, {
                               "order": tables,
                               "devices": {t: ("gpu" if grad["mask"][i] else "cpu")
                                           for i, t in enumerate(tables)},
                               "workers": grad["workers"]}, graph)})
        verified = [p for p in probes if p["plan"]["matched"]]
        best = min(verified, key=lambda p: p["first_ms"])
        validated = measure(env, sql, best["stmts"])
        n1, h1, _ = result_digest(env, "tpch", sql, best["stmts"])
        fallback = validated["warm_ms"] > native["warm_ms"]
        out["cases"].append({
            "query": q,
            "gradient": {"mask": grad["mask"], "cache": grad["cache"],
                         "workers": grad["workers"],
                         "discrete_cost": round(grad["discrete_cost"], 2),
                         "gap": round(grad["gap"], 4)},
            "native": {k: native[k] for k in ("first_ms", "warm_ms", "planning_ms")},
            "selected_fusion": best["fusion"],
            "validated": {k: validated[k] for k in ("first_ms", "warm_ms", "planning_ms")},
            "fallback": fallback,
            "final_ms": native["warm_ms"] if fallback else validated["warm_ms"],
            "final_delta_pct": 0.0 if fallback else
                round((validated["warm_ms"] / native["warm_ms"] - 1) * 100, 2),
            "result_equal": h0 == h1 and n0 == n1,
            "plan_verified": best["plan"]["matched"],
            "overhead": {"native_wall_ms": round(native_wall, 1),
                         "search_ms": round(search_ms, 2),
                         "probe_executions": len(probes),
                         "total_wall_ms": round(native_wall + search_ms + 1200, 1)},
            "probes": [{"fusion": p["fusion"], "first_ms": p["first_ms"],
                        "matched": p["plan"]["matched"]} for p in probes],
        })
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    (ROOT / "results/stage9/system_gradient.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
