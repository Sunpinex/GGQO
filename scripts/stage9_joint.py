#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：联合搜索原型（结构采样 + 设备/驻留梯度）。"""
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
CASES = {
    3: (["customer", "orders", "lineitem"], {(0, 1): "k", (1, 2): "k"}),
    5: (["customer", "orders", "lineitem", "supplier", "nation", "region"],
        {(0, 1): "k", (1, 2): "k", (2, 3): "k", (0, 3): "k", (3, 4): "k", (4, 5): "k"}),
    10: (["customer", "orders", "lineitem", "nation"],
         {(0, 1): "k", (1, 2): "k", (0, 3): "k"}),
    19: (["part", "lineitem"], {(0, 1): "k"}),
}
SPEC = importlib.util.spec_from_file_location(
    "stage8_inject", Path(__file__).with_name("stage8_inject.py"))
INJECT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INJECT)


def prelude(base, tables, devs, cache, workers):
    scan = ";".join(f"scan:{i + 1}={devs[t]}" for i, t in enumerate(tables))
    parts = [f"SET pg_strom.device_map = '{scan}'"]
    if len(tables) > 1:
        joins = ";".join("join:" + ",".join(str(k + 1) for k in range(i + 1)) +
                         f"={'gpu' if all(devs[tables[k]] == 'gpu' for k in range(i + 1)) else 'cpu'}"
                         for i in range(1, len(tables)))
        parts.append(f"SET pg_strom.device_map = '{scan + ';' + joins}'")
        parts.append(f"SET pg_strom.join_order = "
                     f"'{','.join(str(i + 1) for i in range(len(tables)))}'")
    return base + parts + [
        "SET pg_strom.pinned_inner_buffer_threshold = '0'",
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        f"SET pg_strom.enable_gpucache = '{'on' if cache else 'off'}'",
        "SET pg_strom.enable_gpupreagg = 'off'",
        f"SET max_parallel_workers_per_gather = {workers}",
    ]


def run_once(env, sql, stmts):
    doc = json.loads(run_psql(env, "tpch", stmts +
        [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240).out)[0]
    return doc["Execution Time"], doc["Plan"]


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    out = {"iters": 80, "cases": []}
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
            ms, _ = run_once(env, sql, base + ["SET statement_timeout = '0'"])
            native.append(ms)
        native_warm = round(statistics.median(native), 1)

        t0 = time.monotonic()
        res = search.joint_search(graph, rows, widths, params, iters=out["iters"])
        search_ms = (time.monotonic() - t0) * 1000
        desc = res["descriptor"]
        devs = desc["devices"]
        cache = bool(res["solution"].residency[0] > 0)
        workers = (0, 2)[int(abs(res["solution"].parallel[1]) > abs(res["solution"].parallel[0]))]
        stmts = prelude(base, tables, devs, cache, workers)
        try:
            run_once(env, sql, stmts)
            vals = [run_once(env, sql, stmts)[0] for _ in range(3)]
            validated = round(statistics.median(vals), 1)
            plan = run_once(env, sql, stmts)[1]
            verify = INJECT.verify(plan, {"order": desc["order"], "devices": devs,
                                          "workers": workers}, graph)
            n0, h0, _ = result_digest(env, "tpch", sql, base)
            n1, h1, _ = result_digest(env, "tpch", sql, stmts)
            equal = h0 == h1 and n0 == n1
        except Exception as exc:
            validated, verify, equal = None, None, False
        fallback = validated is None or validated > native_warm
        out["cases"].append({
            "query": q,
            "native_warm": native_warm,
            "joint": {"order": desc["order"], "devices": devs, "cache": cache,
                      "workers": workers,
                      "discrete_cost": round(res["discrete_cost"], 2),
                      "relaxed_cost": round(res["relaxed_cost"], 2) if res["relaxed_cost"] else None,
                      "gap": round(res["gap"], 4) if res["gap"] else None,
                      "search_ms": round(search_ms, 1)},
            "validated_ms": validated,
            "delta_pct": round((validated / native_warm - 1) * 100, 2) if validated else None,
            "fallback": fallback,
            "result_equal": equal,
            "plan_verified": verify,
        })
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    (ROOT / "results/stage9/joint_search.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
