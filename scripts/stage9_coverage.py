#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：扩大覆盖的梯度系统（单表与两表查询）。"""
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
from ggqo.labels import plan_pinned  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
CASES = {
    3: (["customer", "orders", "lineitem"],
        {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey"}),
    5: (["customer", "orders", "lineitem", "supplier", "nation", "region"],
        {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey",
         (2, 3): "l_suppkey = s_suppkey", (0, 3): "c_nationkey = s_nationkey",
         (3, 4): "s_nationkey = n_nationkey", (4, 5): "n_regionkey = r_regionkey"}),
    6: (["lineitem"], {}),
    10: (["customer", "orders", "lineitem", "nation"],
         {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey",
          (0, 3): "c_nationkey = n_nationkey"}),
    12: (["lineitem", "orders"],
         {(0, 1): "l_orderkey = o_orderkey"}),
    14: (["lineitem", "part"],
         {(0, 1): "l_partkey = p_partkey"}),
    19: (["part", "lineitem"],
         {(0, 1): "p_partkey = l_partkey"}),
}
SPEC = importlib.util.spec_from_file_location(
    "stage8_inject", Path(__file__).with_name("stage8_inject.py"))
INJECT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INJECT)


def prelude(base, tables, mask, cache, fusion_flag, preagg, workers, pinned="0"):
    scan = ";".join(f"scan:{i + 1}={'gpu' if mask[i] else 'cpu'}"
                    for i in range(len(tables)))
    parts = [f"SET pg_strom.device_map = '{scan}'"]
    if len(tables) > 1:
        joins = ";".join("join:" + ",".join(str(k + 1) for k in range(i + 1)) +
                         f"={'gpu' if all(mask[:i + 1]) else 'cpu'}"
                         for i in range(1, len(tables)))
        parts.append(f"SET pg_strom.device_map = '{scan + ';' + joins}'")
        parts.append(f"SET pg_strom.join_order = "
                     f"'{','.join(str(i + 1) for i in range(len(tables)))}'")
    return base + parts + [
        f"SET pg_strom.pinned_inner_buffer_threshold = '{pinned}'",
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        f"SET pg_strom.enable_gpucache = '{'on' if cache else 'off'}'",
        f"SET pg_strom.enable_fusion = '{'on' if fusion_flag else 'off'}'",
        f"SET pg_strom.enable_gpupreagg = '{'on' if preagg else 'off'}'",
        f"SET max_parallel_workers_per_gather = {workers}",
    ]


def run_once(env, sql, stmts):
    doc = json.loads(run_psql(env, "tpch", stmts +
        [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=300).out)[0]
    return doc["Execution Time"], doc["Plan"]


def measure(env, sql, stmts):
    first, plan = run_once(env, sql, stmts)
    vals = []
    for _ in range(3):
        ms, plan = run_once(env, sql, stmts)
        vals.append(ms)
    return {"first_ms": round(first, 1), "warm_ms": round(statistics.median(vals), 1),
            "plan": plan}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    out = {"cases": []}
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

        native = measure(env, sql, base)
        n0, h0, _ = result_digest(env, "tpch", sql, base)
        t0 = time.monotonic()
        grad = search.gradient_device(graph, rows, widths, params, steps=200, lr=1.0)
        search_ms = (time.monotonic() - t0) * 1000

        probes = []
        for fusion_flag in (False, True):
            for preagg in (False, True):
                for pinned in ("0", "2MB"):
                    stmts = prelude(base, tables, grad["mask"], grad["cache"],
                                    fusion_flag, preagg, grad["workers"], pinned)
                    first, plan = run_once(env, sql, stmts)
                    probes.append({"fusion_flag": fusion_flag, "preagg": preagg,
                                   "pinned_setting": pinned,
                                   "pinned": plan_pinned(plan),
                                   "first_ms": round(first, 1), "stmts": stmts,
                                   "plan": INJECT.verify(plan, {
                                       "order": tables,
                                       "devices": {t: ("gpu" if grad["mask"][i] else "cpu")
                                                   for i, t in enumerate(tables)},
                                       "workers": grad["workers"]}, graph)})
        verified = [p for p in probes if p["plan"]["matched"]]
        if not verified:
            out["cases"].append({"query": q, "native_ms": native["warm_ms"],
                                 "fallback": True, "reason": "no-verified"})
            continue
        best = min(verified, key=lambda p: p["first_ms"])
        validated = measure(env, sql, best["stmts"])
        n1, h1, _ = result_digest(env, "tpch", sql, best["stmts"])
        fallback = validated["warm_ms"] > native["warm_ms"]
        out["cases"].append({
            "query": q, "tables": len(tables),
            "native_ms": native["warm_ms"],
            "gradient": {"mask": grad["mask"], "cache": grad["cache"],
                         "workers": grad["workers"],
                         "cost_ms": round(grad["discrete_cost"], 2)},
            "fusion_flag": best["fusion_flag"],
            "preagg": best["preagg"],
            "pinned_setting": best["pinned_setting"],
            "pinned_used": best["pinned"],
            "validated_ms": validated["warm_ms"],
            "fallback": fallback,
            "final_ms": native["warm_ms"] if fallback else validated["warm_ms"],
            "final_delta_pct": 0.0 if fallback else
                round((validated["warm_ms"] / native["warm_ms"] - 1) * 100, 2),
            "result_equal": h0 == h1 and n0 == n1,
            "plan_verified": best["plan"]["matched"],
            "search_ms": round(search_ms, 2),
        })
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    (ROOT / "results/stage9/coverage.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
