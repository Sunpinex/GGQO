#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：估计器替换对照。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo import estimator, search  # noqa: E402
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


def naive_predict(params, rec):
    return max(1.0, float(rec["left_card"]) * float(rec["right_card"]) * 0.1)


def prelude(base, tables, desc):
    n = len(tables)
    order = [tables.index(t) for t in desc["order"]]
    devs = desc["devices"]
    scan = ";".join(f"scan:{i + 1}={devs[t]}" for i, t in enumerate(tables))
    joins = ";".join("join:" + ",".join(str(k + 1) for k in order[:i + 1]) +
                     f"={'gpu' if all(devs[tables[k]] == 'gpu' for k in order[:i + 1]) else 'cpu'}"
                     for i in range(1, n))
    return base + [
        f"SET pg_strom.device_map = '{scan + ';' + joins}'",
        f"SET pg_strom.join_order = '{','.join(str(k + 1) for k in order)}'",
        "SET pg_strom.pinned_inner_buffer_threshold = '2MB'",
        "SET enable_mergejoin = 'off'", "SET enable_nestloop = 'off'",
        "SET pg_strom.enable_gpucache = 'on'",
        "SET pg_strom.enable_fusion = 'on'",
        "SET pg_strom.enable_gpupreagg = 'off'",
        "SET max_parallel_workers_per_gather = 2",
    ]


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    original = estimator.predict_rows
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
        rec = {"query": q, "variants": {}}
        for name, fn in (("stage8", original), ("naive_product", naive_predict)):
            estimator.predict_rows = fn
            res = search.joint_search(graph, rows, widths, params)
            desc = res["descriptor"]
            stmts = prelude(base, tables, desc)
            vals = []
            try:
                for _ in range(3):
                    doc = json.loads(run_psql(env, "tpch", stmts +
                        [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=300).out)[0]
                    vals.append(doc["Execution Time"])
                n0, h0, _ = result_digest(env, "tpch", sql, base)
                n1, h1, _ = result_digest(env, "tpch", sql, stmts)
                rec["variants"][name] = {"order": desc["order"],
                                         "cost": round(res["discrete_cost"], 2),
                                         "ms": round(statistics.median(vals), 1),
                                         "equal": h0 == h1 and n0 == n1}
            except Exception as exc:
                rec["variants"][name] = {"error": str(exc)[:120]}
        estimator.predict_rows = original
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    (ROOT / "results/stage11/estimator_replace.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
