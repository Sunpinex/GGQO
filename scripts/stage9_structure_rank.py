#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：结构排序的秩相关与成对排序检验。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

TABLES = {
    3: ["customer", "orders", "lineitem"],
    5: ["customer", "orders", "lineitem", "supplier", "nation", "region"],
    10: ["customer", "orders", "lineitem", "nation"],
    19: ["part", "lineitem"],
}
FEATURES = ["cost", "probe_rows", "max_inter", "sum_inter", "final_rows",
            "first_rows", "last_rows", "max_rows_pos", "ascending"]


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    counts = {q: {t: int(run_psql(env, "tpch", [f"SELECT count(*) FROM {t}"]).out.strip())
                  for t in tables} for q, tables in TABLES.items()}
    data = json.loads((ROOT / "results/stage9/structure_data.json").read_text())
    points = []
    for case in data["cases"]:
        q = case["query"]
        for o in case["orders"]:
            if o["ms"] is None:
                continue
            order = [TABLES[q].index(r) for r in o["order"]]
            first = counts[q][o["order"][0]]
            last = counts[q][o["order"][-1]]
            maxrel = max(TABLES[q], key=lambda t: counts[q][t])
            pos = o["order"].index(maxrel)
            points.append({"query": q, "order": o["order"], "ms": o["ms"],
                           "cost": o["cost"], "probe_rows": o["probe_rows"],
                           "max_inter": o["max_inter"], "sum_inter": o["sum_inter"],
                           "final_rows": o["final_rows"], "first_rows": first,
                           "last_rows": last, "max_rows_pos": pos,
                           "ascending": 1.0 if order == sorted(order) else 0.0})

    def spearman(x, y):
        rx = np.argsort(np.argsort(x))
        ry = np.argsort(np.argsort(y))
        return float(np.corrcoef(rx, ry)[0, 1])

    out = {"n_points": len(points), "rank_corr": [], "single_top1": [],
           "pairwise": {}}
    for q in sorted({p["query"] for p in points}):
        sub = [p for p in points if p["query"] == q]
        if len(sub) < 3:
            continue
        for f in FEATURES:
            x = np.array([p[f] for p in sub], dtype=float)
            y = np.array([p["ms"] for p in sub], dtype=float)
            out["rank_corr"].append({"query": q, "feature": f,
                                     "spearman": round(spearman(x, y), 3)})
    for f in FEATURES:
        hit = tot = 0
        for q in sorted({p["query"] for p in points}):
            sub = [p for p in points if p["query"] == q]
            if len(sub) >= 3:
                tot += 1
                if min(sub, key=lambda p: p[f])["ms"] == min(p["ms"] for p in sub):
                    hit += 1
        out["single_top1"].append({"feature": f, "hit": hit, "total": tot})

    # 成对排序：留一查询训练/测试
    pairs = []
    for q in sorted({p["query"] for p in points}):
        sub = [p for p in points if p["query"] == q]
        for i in range(len(sub)):
            for j in range(len(sub)):
                if i == j or sub[i]["ms"] == sub[j]["ms"]:
                    continue
                diff = np.array([sub[i][f] - sub[j][f] for f in FEATURES])
                pairs.append({"query": q, "x": diff, "y": 1.0 if sub[i]["ms"] < sub[j]["ms"] else 0.0})
    results = []
    for held in sorted({p["query"] for p in points}):
        train = [p for p in pairs if p["query"] != held]
        test = [p for p in points if p["query"] == held and len(points) >= 3]
        if len(train) < 4 or len(test) < 3:
            continue
        w = np.zeros(len(FEATURES))
        X = np.stack([p["x"] for p in train])
        y = np.array([p["y"] for p in train])
        for _ in range(500):
            z = X @ w
            grad = X.T @ (1.0 / (1.0 + np.exp(-z)) - y) / len(y) + 1e-3 * w
            w -= 0.1 * grad
        best = min(test, key=lambda p: float(np.dot([p[f] for f in FEATURES], w)))
        results.append({"held_out": held, "top1_ok": best["ms"] == min(p["ms"] for p in test),
                        "weights": [round(float(v), 4) for v in w]})
    out["pairwise"] = {"folds": results}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (ROOT / "results/stage9/structure_rank.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
