#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：拟合构建 + 探测的结构代价系数。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo import search  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.config import load_env  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402

TABLES = {
    3: ["customer", "orders", "lineitem"],
    5: ["customer", "orders", "lineitem", "supplier", "nation", "region"],
    6: ["lineitem"],
    10: ["customer", "orders", "lineitem", "nation"],
    12: ["lineitem", "orders"],
    14: ["lineitem", "part"],
    19: ["part", "lineitem"],
}
GRAPH_PREDS = {
    3: {(0, 1): "k", (1, 2): "k"},
    5: {(0, 1): "k", (1, 2): "k", (2, 3): "k", (0, 3): "k", (3, 4): "k", (4, 5): "k"},
    6: {},
    10: {(0, 1): "k", (1, 2): "k", (0, 3): "k"},
    12: {(0, 1): "k"},
    14: {(0, 1): "k"},
    19: {(0, 1): "k"},
}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    rows_cache = {}
    widths_cache = {}

    def stats(tables):
        key = tuple(tables)
        if key not in rows_cache:
            rows_cache[key] = {t: int(run_psql(env, "tpch",
                [f"SELECT count(*) FROM {t}"]).out.strip()) for t in tables}
            widths_cache[key] = {}
            for t in tables:
                widths_cache[key][t] = int(run_psql(env, "tpch",
                    ["SELECT coalesce(max(avg_width), 16) FROM pg_stats "
                     f"WHERE tablename = '{t}'"]).out.strip() or 16)
        return rows_cache[key], widths_cache[key]

    points = []  # (base, probe_sum, measured, query, label)
    cov = json.loads((ROOT / "results/stage9/coverage.json").read_text())
    for c in cov["cases"]:
        q = c["query"]
        tables = TABLES[q]
        graph = QueryGraph(tables, GRAPH_PREDS[q])
        rows, widths = stats(tables)
        g = c["gradient"]
        b = search.score_breakdown(
            graph, list(range(len(tables))), np.array([1.0 if m else 0.0 for m in g["mask"]]),
            1.0 if g["cache"] else 0.0, g["workers"], rows, widths, params)
        points.append((b["cost"], b["probe_rows"], c["validated_ms"], q, "coverage"))

    ss = json.loads((ROOT / "results/stage9/structure_safe.json").read_text())
    for c in ss["cases"]:
        q = c["query"]
        tables = TABLES[q]
        graph = QueryGraph(tables, GRAPH_PREDS[q])
        rows, widths = stats(tables)
        for p in c["probes"]:
            if p.get("probe_ms") is None:
                continue
            order = [tables.index(r) for r in p["order"]]
            probs = np.array([1.0 if p["devices"].get(t) == "gpu" else 0.0 for t in tables])
            b = search.score_breakdown(
                graph, order, probs, 1.0 if p.get("cache") else 0.0,
                p.get("workers", 2), rows, widths, params)
            points.append((b["cost"], b["probe_rows"], p["probe_ms"], q, p["seed"]))

    X = np.array([[p[0], p[1]] for p in points], dtype=float)
    y = np.array([p[2] for p in points], dtype=float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    out = {
        "alpha_build": round(float(coef[0]), 4),
        "gamma_probe_ms_per_row": round(float(coef[1]), 8),
        "r2": round(1 - ss_res / ss_tot, 4),
        "n": len(points),
        "points": [{"query": p[3], "label": p[4], "base_ms": round(p[0], 2),
                    "probe_rows": round(p[1], 1), "measured_ms": p[2],
                    "predicted_ms": round(float(pred[i]), 1)}
                   for i, p in enumerate(points)],
    }
    # 每个查询内部排序是否与实测一致
    rank = []
    for q in sorted({p[3] for p in points}):
        subset = [i for i, p in enumerate(points) if p[3] == q and p[4] != "coverage"]
        if len(subset) >= 2:
            best_pred = min(subset, key=lambda i: pred[i])
            best_meas = min(subset, key=lambda i: y[i])
            rank.append({"query": q, "top_matches": best_pred == best_meas,
                         "n_candidates": len(subset)})
    out["ranking"] = rank
    print(json.dumps({k: out[k] for k in ("alpha_build", "gamma_probe_ms_per_row", "r2", "n")},
                     ensure_ascii=False, indent=1))
    (ROOT / "results/stage9/structure_fit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
