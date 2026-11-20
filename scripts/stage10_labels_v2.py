#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 10：固定预算的方向标签集（v2）。"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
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
    3: (["customer", "orders", "lineitem"], {(0, 1): "k", (1, 2): "k"}),
    12: (["lineitem", "orders"], {(0, 1): "k"}),
    14: (["lineitem", "part"], {(0, 1): "k"}),
    19: (["part", "lineitem"], {(0, 1): "k"}),
}
SPEC = importlib.util.spec_from_file_location(
    "stage8_inject", Path(__file__).with_name("stage8_inject.py"))
INJECT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INJECT)
REPS = 3
UNDECIDABLE_PCT = 3.0


def prelude(base, tables, mask, order, cache, pinned, fusion, build=""):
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
        f"SET pg_strom.join_build = '{build}'",
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        f"SET pg_strom.enable_gpucache = '{'on' if cache else 'off'}'",
        f"SET pg_strom.enable_fusion = '{'on' if fusion else 'off'}'",
        "SET pg_strom.enable_gpupreagg = 'off'",
        "SET max_parallel_workers_per_gather = 0",
    ]


def measure(env, sql, stmts):
    run_psql(env, "tpch", stmts + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240)
    vals, plan = [], None
    for _ in range(REPS):
        res = run_psql(env, "tpch", stmts +
                       [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240)
        if res.rc != 0:
            raise RuntimeError(res.err.strip()[:120])
        doc = json.loads(res.out)[0]
        vals.append(doc["Execution Time"])
        plan = doc["Plan"]
    return round(statistics.median(vals), 1), vals, plan


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    out = {"version": "stage10-labels-v2", "reps": REPS + 1,
           "undecidable_pct": UNDECIDABLE_PCT, "cases": []}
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
        base_desc = {"mask": mask, "order": order, "cache": True,
                     "pinned": "0", "fusion": False, "build": ""}
        base_stmts = prelude(base, tables, mask, order, True, "0", False)
        base_ms, base_vals, base_plan = measure(env, sql, base_stmts)
        n0, h0, _ = result_digest(env, "tpch", sql, base_stmts)

        variants = []
        if n > 1:
            variants.append(("device_last_cpu",
                             dict(base_desc, mask=mask[:-1] + [False])))
            variants.append(("order_reversed",
                             dict(base_desc, order=list(reversed(order)))))
            if n >= 3:
                variants.append(("order_swap_0_1",
                                 dict(base_desc, order=[1, 0] + order[2:])))
        variants.append(("cache_off", dict(base_desc, cache=False)))
        variants.append(("pinned_2mb", dict(base_desc, pinned="2MB")))
        variants.append(("fusion_on", dict(base_desc, fusion=True)))
        if n > 1:
            variants.append(("build_swap",
                             dict(base_desc, build="%s=%s" % (
                                 ",".join(str(i + 1) for i in range(n)),
                                 ",".join(str(i + 1) for i in range(n - 1))))))

        pairs = []
        for name, v in variants:
            stmts = prelude(base, tables, v["mask"], v["order"], v["cache"],
                            v["pinned"], v["fusion"], v["build"])
            try:
                ms, vals, plan = measure(env, sql, stmts)
                n1, h1, _ = result_digest(env, "tpch", sql, stmts)
                delta = ms - base_ms
                rel = delta / base_ms
                noise = (statistics.pstdev(vals) + statistics.pstdev(base_vals)) / base_ms
                undecidable = abs(rel) < UNDECIDABLE_PCT / 100 or abs(rel) <= noise
                pred_base = search.score_order(graph, order, [1.0] * n, 1.0, 0,
                                               rows, widths, params)
                pred_var = search.score_order(graph, v["order"],
                                              [1.0 if m else 0.0 for m in v["mask"]],
                                              1.0 if v["cache"] else 0.0, 0,
                                              rows, widths, params)
                pairs.append({"block": name, "equal": h0 == h1 and n0 == n1,
                              "base_ms": base_ms, "variant_ms": ms,
                              "delta_ms": round(delta, 1),
                              "relative": round(rel, 4),
                              "undecidable": undecidable,
                              "predicted_delta": round(pred_var - pred_base, 2),
                              "predicted_sign": ("worse" if pred_var > pred_base else
                                                 "better" if pred_var < pred_base else "same"),
                              "actual_sign": ("worse" if delta > 0 else
                                              "better" if delta < 0 else "same"),
                              "pinned": plan_pinned(plan)})
            except Exception as exc:
                pairs.append({"block": name, "error": str(exc)[:120]})
        out["cases"].append({"query": q, "base_ms": base_ms, "pairs": pairs})
        print(json.dumps(out["cases"][-1], ensure_ascii=False), flush=True)
    p = ROOT / "results/exp5_direction"
    p.mkdir(parents=True, exist_ok=True)
    (p / "direction_labels_v2.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
