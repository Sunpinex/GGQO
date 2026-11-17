#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：端到端系统入口。

SQL -> 表示 -> 候选生成与模型排序 -> 实测探测 -> 复核 -> 原生门禁
    -> 注入执行 -> 结果校验，并记录规划、搜索、探测、复核与执行开销。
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
                     f"={'gpu' if mask[i] else 'cpu'}"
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


def measure(env, sql, prelude, reps):
    vals, planning, plan = [], [], None
    for _ in range(reps):
        doc = json.loads(run_psql(env, "tpch", prelude +
            [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=300).out)[0]
        vals.append(doc["Execution Time"])
        planning.append(doc.get("Planning Time", 0.0))
        plan = doc["Plan"]
    return statistics.median(vals), statistics.median(planning), plan


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    out = {"top_k": 3, "cases": []}
    for q, tables in TABLES.items():
        graph = QueryGraph(tables, {}) if False else QueryGraph(tables, {
            (i, i + 1): "k = k" for i in range(len(tables) - 1)})
        rows = {t: int(run_psql(env, "tpch", [f"SELECT count(*) FROM {t}"]).out.strip())
                for t in tables}
        widths = {}
        for t in tables:
            widths[t] = int(run_psql(env, "tpch",
                ["SELECT coalesce(max(avg_width), 16) FROM pg_stats "
                 f"WHERE tablename = '{t}'"]).out.strip() or 16)
        sql = qfile(q).read_text().strip().rstrip(";")

        t_native = time.monotonic()
        native_ms, native_planning, _ = measure(env, sql, base, 3)
        native_wall = (time.monotonic() - t_native) * 1000
        n0, h0, _ = result_digest(env, "tpch", sql, base)

        t_search = time.monotonic()
        order = list(range(len(tables)))
        scored = []
        for mask in itertools.product([False, True], repeat=len(tables)):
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
        for cost, mask, cache, fusion, workers in top:
            prelude = prelude_for(base, tables, mask, cache, fusion, workers)
            ms, planning, plan = measure(env, sql, prelude, 1)
            probes.append({"cost_ms": round(cost, 2), "mask": mask, "cache": cache,
                           "fusion": fusion, "workers": workers,
                           "probe_ms": round(ms, 1),
                           "plan": INJECT.verify(plan, {
                               "order": tables,
                               "devices": {t: ("gpu" if mask[i] else "cpu")
                                           for i, t in enumerate(tables)},
                               "workers": workers}, graph)})
        probe_ms = (time.monotonic() - t_probe) * 1000
        verified = [p for p in probes if p["plan"]["matched"]]
        if not verified:
            out["cases"].append({"query": q, "native_ms": round(native_ms, 1),
                                 "fallback": True, "final": "native",
                                 "final_delta_pct": 0.0,
                                 "reason": "no-verified-candidate",
                                 "probes": probes})
            print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
            continue
        best = min(verified, key=lambda p: p["probe_ms"])
        best_prelude = prelude_for(base, tables, best["mask"], best["cache"],
                                   best["fusion"], best["workers"])
        t_val = time.monotonic()
        validated, val_planning, val_plan = measure(env, sql, best_prelude, 3)
        validate_ms = (time.monotonic() - t_val) * 1000
        n1, h1, _ = result_digest(env, "tpch", sql, best_prelude)

        fallback = validated > native_ms
        out["cases"].append({
            "query": q,
            "native_ms": round(native_ms, 1),
            "selected": {"mask": best["mask"], "cache": best["cache"],
                         "fusion": best["fusion"], "workers": best["workers"],
                         "probe_ms": best["probe_ms"]},
            "validated_ms": round(validated, 1),
            "selected_delta_pct": round((validated / native_ms - 1) * 100, 2),
            "fallback": fallback,
            "final_ms": round(native_ms if fallback else validated, 1),
            "final_delta_pct": 0.0 if fallback else round((validated / native_ms - 1) * 100, 2),
            "result_equal": h0 == h1 and n0 == n1,
            "plan_verified": best["plan"]["matched"],
            "overhead": {
                "native_wall_ms": round(native_wall, 1),
                "search_ms": round(search_ms, 2),
                "probe_ms": round(probe_ms, 1),
                "validate_ms": round(validate_ms, 1),
                "planning_ms": round(statistics.median([native_planning, val_planning]), 3),
                "probe_executions": len(probes),
            },
            "probes": probes,
        })
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    p = ROOT / "results/stage9"
    (p / "system_runs.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
