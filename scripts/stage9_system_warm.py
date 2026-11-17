#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：稳态口径的端到端系统。

每个方案先预热一次，再取三次中位；门禁按稳态耗时比较。
"""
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

from ggqo2 import search  # noqa: E402
from ggqo2.config import load_env  # noqa: E402
from ggqo2.db import result_digest, run_psql  # noqa: E402
from ggqo2.representation import QueryGraph  # noqa: E402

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


def qfile(q):
    for name in (f"tpch-{q}.sql", f"tpch-{q:02d}.sql"):
        if (QUERY_DIR / name).exists():
            return QUERY_DIR / name
    raise FileNotFoundError(q)


def prelude_for(base, tables, mask, cache, fusion, workers):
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


def run_once(env, sql, prelude):
    doc = json.loads(run_psql(env, "tpch", prelude +
        [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=300).out)[0]
    return doc["Execution Time"], doc.get("Planning Time", 0.0), doc["Plan"]


def measure(env, sql, prelude, warm_reps=3, warmup=True):
    first = None
    planning = []
    plan = None
    if warmup:
        ms, pt, plan = run_once(env, sql, prelude)
        first = round(ms, 1)
        planning.append(pt)
    vals = []
    for _ in range(warm_reps):
        ms, pt, plan = run_once(env, sql, prelude)
        vals.append(ms)
        planning.append(pt)
    return {"first_ms": first,
            "warm_ms": round(statistics.median(vals), 1) if vals else None,
            "planning_ms": round(statistics.median(planning), 3) if planning else None,
            "plan": plan}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    out = {"top_k": 8, "protocol": "warmup-1 + median-3", "cases": []}
    for q, tables in TABLES.items():
        graph = QueryGraph(tables, {(i, i + 1): "k = k" for i in range(len(tables) - 1)})
        rows = {t: int(run_psql(env, "tpch", [f"SELECT count(*) FROM {t}"]).out.strip())
                for t in tables}
        widths = {}
        for t in tables:
            widths[t] = int(run_psql(env, "tpch",
                ["SELECT coalesce(max(avg_width), 16) FROM pg_stats "
                 f"WHERE tablename = '{t}'"]).out.strip() or 16)
        sql = qfile(q).read_text().strip().rstrip(";")

        t_native = time.monotonic()
        native = measure(env, sql, base)
        native_wall = (time.monotonic() - t_native) * 1000
        n0, h0, _ = result_digest(env, "tpch", sql, base)

        t_search = time.monotonic()
        order = list(range(len(tables)))
        mask = tuple([True] * len(tables))
        scored = []
        for cache, fusion, workers in itertools.product((False, True),
                                                        (False, True), (0, 2)):
            cost = search.score_order(graph, order, np.array(mask, dtype=float),
                                      float(cache), workers, rows, widths, params)
            scored.append((cost, mask, cache, fusion, workers))
        scored.sort(key=lambda x: x[0])
        search_ms = (time.monotonic() - t_search) * 1000
        top = scored[:out["top_k"]]

        t_probe = time.monotonic()
        probes = []
        for cost, m, cache, fusion, workers in top:
            prelude = prelude_for(base, tables, m, cache, fusion, workers)
            first, planning, plan = run_once(env, sql, prelude)
            probes.append({"cost_ms": round(cost, 2), "mask": m, "cache": cache,
                           "fusion": fusion, "workers": workers,
                           "probe_ms": round(first, 1),
                           "plan": INJECT.verify(plan, {
                               "order": tables,
                               "devices": {t: ("gpu" if m[i] else "cpu")
                                           for i, t in enumerate(tables)},
                               "workers": workers}, graph)})
        probe_ms = (time.monotonic() - t_probe) * 1000
        verified = [p for p in probes if p["plan"]["matched"]]
        if not verified:
            out["cases"].append({"query": q, "native": native,
                                 "fallback": True, "reason": "no-verified-candidate"})
            continue
        best = min(verified, key=lambda p: p["probe_ms"])
        best_prelude = prelude_for(base, tables, best["mask"], best["cache"],
                                   best["fusion"], best["workers"])
        t_val = time.monotonic()
        validated = measure(env, sql, best_prelude)
        validate_ms = (time.monotonic() - t_val) * 1000
        n1, h1, _ = result_digest(env, "tpch", sql, best_prelude)

        fallback = validated["warm_ms"] > native["warm_ms"]
        out["cases"].append({
            "query": q,
            "native": native,
            "selected": {"mask": best["mask"], "cache": best["cache"],
                         "fusion": best["fusion"], "workers": best["workers"],
                         "probe_ms": best["probe_ms"]},
            "validated": validated,
            "selected_delta_pct": round((validated["warm_ms"] / native["warm_ms"] - 1) * 100, 2),
            "fallback": fallback,
            "final_ms": native["warm_ms"] if fallback else validated["warm_ms"],
            "final_delta_pct": 0.0 if fallback else
                round((validated["warm_ms"] / native["warm_ms"] - 1) * 100, 2),
            "result_equal": h0 == h1 and n0 == n1,
            "plan_verified": best["plan"]["matched"],
            "overhead": {"native_wall_ms": round(native_wall, 1),
                         "search_ms": round(search_ms, 2),
                         "probe_ms": round(probe_ms, 1),
                         "validate_ms": round(validate_ms, 1),
                         "probe_executions": len(probes)},
            "probes": probes,
        })
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    p = ROOT / "results/stage9"
    (p / "system_warm.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
