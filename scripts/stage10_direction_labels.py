#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 10：小子图方向标签采集。"""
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
    19: (["part", "lineitem"], {(0, 1): "k"}),
}
SPEC = importlib.util.spec_from_file_location(
    "stage8_inject", Path(__file__).with_name("stage8_inject.py"))
INJECT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INJECT)


def prelude(base, tables, mask, order, cache, pinned, fusion=False):
    scan = ";".join(f"scan:{i + 1}={'gpu' if mask[i] else 'cpu'}"
                    for i in range(len(tables)))
    parts = [f"SET pg_strom.device_map = '{scan}'"]
    if len(tables) > 1:
        joins = ";".join("join:" + ",".join(str(k + 1) for k in range(i + 1)) +
                         f"={'gpu' if all(mask[:i + 1]) else 'cpu'}"
                         for i in range(1, len(tables)))
        parts.append(f"SET pg_strom.device_map = '{scan + ';' + joins}'")
        parts.append(f"SET pg_strom.join_order = "
                     f"'{','.join(str(i + 1) for i in order)}'")
    return base + parts + [
        f"SET pg_strom.pinned_inner_buffer_threshold = '{pinned}'",
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        f"SET pg_strom.enable_gpucache = '{'on' if cache else 'off'}'",
        f"SET pg_strom.enable_gpuprefetch = 'off'",
        f"SET pg_strom.enable_fusion = '{'on' if fusion else 'off'}'",
        "SET pg_strom.enable_gpupreagg = 'off'",
        "SET max_parallel_workers_per_gather = 0",
    ]


def measure(env, sql, stmts, reps=3):
    run_once = None
    try:
        doc = json.loads(run_psql(env, "tpch", stmts +
            [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240).out)[0]
    except Exception:
        doc = None
    vals = []
    for _ in range(reps):
        res = run_psql(env, "tpch", stmts +
                       [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240)
        if res.rc != 0:
            raise RuntimeError(res.err.strip()[:120])
        vals.append(json.loads(res.out)[0]["Execution Time"])
    return round(statistics.median(vals), 1), vals


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    out = {"version": "stage10-2026-11-17", "undecidable_pct": 3.0, "cases": []}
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
        n = len(tables)
        order = list(range(n))
        mask = [True] * n
        base_stmts = prelude(base, "", tables, order) if False else prelude(
            base, tables, mask, order, True, "0")
        base_ms, base_vals = measure(env, sql, base_stmts)
        n0, h0, _ = result_digest(env, "tpch", sql, base_stmts)

        variants = {
            "device_last_cpu": {"mask": mask[:-1] + [False], "order": order,
                                "cache": True, "pinned": "0"},
            "order_reversed": {"mask": mask, "order": list(reversed(order)),
                               "cache": True, "pinned": "0"},
            "cache_off": {"mask": mask, "order": order, "cache": False,
                          "pinned": "0"},
            "pinned_2mb": {"mask": mask, "order": order, "cache": True,
                           "pinned": "2MB"},
        }
        pairs = []
        for name, v in variants.items():
            stmts = prelude(base, tables, v["mask"], v["order"], v["cache"], v["pinned"])
            try:
                ms, vals = measure(env, sql, stmts)
                n1, h1, _ = result_digest(env, "tpch", sql, stmts)
                equal = h0 == h1 and n0 == n1
                delta = ms - base_ms
                rel = abs(delta) / base_ms
                noise = (statistics.pstdev(vals) + statistics.pstdev(base_vals)) / base_ms
                undecidable = rel < out["undecidable_pct"] / 100 or rel <= noise
                pred_base = search.score_order(graph, order, [1.0] * n, 1.0, 0,
                                               rows, widths, params)
                pred_var = search.score_order(graph, v["order"],
                                              [1.0 if m else 0.0 for m in v["mask"]],
                                              1.0 if v["cache"] else 0.0, 0,
                                              rows, widths, params)
                pairs.append({"block": name, "equal": equal,
                              "base_ms": base_ms, "variant_ms": ms,
                              "delta_ms": round(delta, 1),
                              "relative": round(delta / base_ms, 4),
                              "undecidable": undecidable,
                              "predicted_base": round(pred_base, 2),
                              "predicted_variant": round(pred_var, 2),
                              "predicted_sign": ("worse" if pred_var > pred_base else
                                                 "better" if pred_var < pred_base else "same"),
                              "actual_sign": ("worse" if delta > 0 else
                                              "better" if delta < 0 else "same")})
            except Exception as exc:
                pairs.append({"block": name, "error": str(exc)[:120]})
        out["cases"].append({"query": q, "base_ms": base_ms, "pairs": pairs})
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    (ROOT / "results/exp5_direction/direction_labels.json").parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "results/exp5_direction/direction_labels.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
