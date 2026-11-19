#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：带执行时限的结构候选筛选。"""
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
from ggqo.representation import QueryGraph, decode  # noqa: E402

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


def prelude(base, tables, desc, timeout_ms):
    order = [tables.index(r) for r in desc["order"]]
    scan = ";".join(f"scan:{i + 1}={desc['devices'][r]}"
                    for i, r in enumerate(tables))
    joins = ";".join("join:" + ",".join(str(k + 1) for k in order[:i + 1]) +
                     f"={'gpu' if all(desc['devices'][tables[k]] == 'gpu' for k in order[:i + 1]) else 'cpu'}"
                     for i in range(1, len(order)))
    return base + [
        f"SET pg_strom.device_map = '{scan + ';' + joins}'",
        f"SET pg_strom.join_order = '{','.join(str(k + 1) for k in order)}'",
        "SET pg_strom.pinned_inner_buffer_threshold = '0'",
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        f"SET pg_strom.enable_gpucache = '{'on' if desc['cache'] else 'off'}'",
        "SET pg_strom.enable_gpupreagg = 'off'",
        f"SET max_parallel_workers_per_gather = {desc['workers']}",
        f"SET statement_timeout = '{timeout_ms}ms'",
    ]


def run_once(env, sql, stmts):
    res = run_psql(env, "tpch", stmts +
                   [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=120)
    if res.rc != 0:
        raise RuntimeError(res.err.strip()[:120])
    doc = json.loads(res.out)[0]
    return doc["Execution Time"], doc["Plan"]


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    out = {"candidates_per_query": 4, "cases": []}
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

        native = []
        for _ in range(3):
            ms, _ = run_once(env, sql, base + ["SET statement_timeout = '0'"])
            native.append(ms)
        native_warm = round(statistics.median(native), 1)
        budget = max(500, int(native_warm * 2))
        n0, h0, _ = result_digest(env, "tpch", sql, base)

        candidates = []
        for seed in (0, 1, 2):
            res = search.search(graph, rows, widths, params, budget=120,
                                restarts=1, seed=seed)
            d = res.descriptor
            candidates.append({"order": d["order"], "devices": d["devices"],
                               "cache": bool(res.solution.residency[0] > 0),
                               "workers": (0, 2)[int(abs(res.solution.parallel[1]) > abs(res.solution.parallel[0]))],
                               "seed": seed, "cost_ms": round(res.cost, 2)})
        ascending = {"order": tables, "devices": {t: "gpu" for t in tables},
                     "cache": True, "workers": 2, "seed": "ascending",
                     "cost_ms": None}
        candidates.append(ascending)

        probes = []
        seen = set()
        for cand in candidates:
            key = tuple(cand["order"])
            if key in seen:
                continue
            seen.add(key)
            stmts = prelude(base, tables, cand, budget)
            try:
                ms, plan = run_once(env, sql, stmts)
                verify = INJECT.verify(plan, {"order": cand["order"],
                                              "devices": cand["devices"],
                                              "workers": cand["workers"]}, graph)
                probes.append({"order": cand["order"], "devices": cand["devices"],
                               "cache": cand["cache"], "workers": cand["workers"],
                               "seed": cand["seed"], "cost_ms": cand["cost_ms"],
                               "probe_ms": round(ms, 1),
                               "timeout": False, "matched": verify["matched"]})
            except Exception as exc:
                probes.append({"order": cand["order"], "devices": cand["devices"],
                               "cache": cand["cache"], "workers": cand["workers"],
                               "seed": cand["seed"], "cost_ms": cand["cost_ms"],
                               "probe_ms": None,
                               "timeout": "timeout" in str(exc).lower(),
                               "error": str(exc)[:120], "matched": False})
        ok = [p for p in probes if p["probe_ms"] is not None and p["matched"]]
        fallback = not ok
        final_ms = native_warm
        if ok:
            best = min(ok, key=lambda p: p["probe_ms"])
            stmts = prelude(base, tables, best, budget)
            try:
                warm = round(statistics.median([run_once(env, sql, stmts)[0] for _ in range(2)]), 1)
            except Exception:
                warm = None
            if warm is not None and warm <= native_warm:
                n1, h1, _ = result_digest(env, "tpch", sql, stmts)
                final_ms = warm
                equal = h0 == h1 and n0 == n1
            else:
                fallback, equal = True, False
        else:
            equal = False
        out["cases"].append({
            "query": q, "native_warm": native_warm, "timeout_ms": budget,
            "probes": probes, "fallback": fallback,
            "final_ms": final_ms if not fallback else native_warm,
            "final_delta_pct": 0.0 if fallback else round((final_ms / native_warm - 1) * 100, 2),
            "result_equal": equal,
        })
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    (ROOT / "results/stage9/structure_safe.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
