#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：结构松弛—离散间隙。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo import search  # noqa: E402
from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.representation import (QueryGraph, _dfs_order, _kruskal,
                                  sample_tree)  # noqa: E402

TABLES = {
    3: ["customer", "orders", "lineitem"],
    5: ["customer", "orders", "lineitem", "supplier", "nation", "region"],
    10: ["customer", "orders", "lineitem", "nation"],
    19: ["part", "lineitem"],
}
BEST_ORDER = {
    3: [0, 1, 2],
    5: [0, 1, 2, 3, 4, 5],
    10: [1, 0, 2, 3],
    19: [0, 1],
}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    out = {"samples": 200, "cases": []}
    rng = np.random.default_rng(0)
    for q, tables in TABLES.items():
        graph = QueryGraph(tables, {(i, i + 1): "k" for i in range(len(tables) - 1)})
        rows = {t: int(run_psql(env, "tpch", [f"SELECT count(*) FROM {t}"]).out.strip())
                for t in tables}
        widths = {}
        for t in tables:
            widths[t] = int(run_psql(env, "tpch",
                ["SELECT coalesce(max(avg_width), 16) FROM pg_stats "
                 f"WHERE tablename = '{t}'"]).out.strip() or 16)
        scores = np.full((graph.n, graph.n), 0.5)
        for i in range(graph.n):
            for j in range(i + 1, graph.n):
                if graph.edge_pred(i, j):
                    scores[i, j] = scores[j, i] = 0.5
        probs = np.ones(graph.n)
        cache, workers = 1.0, 2

        best = np.zeros((graph.n, graph.n))
        for a, b in zip(BEST_ORDER[q], BEST_ORDER[q][1:]):
            best[a, b] = best[b, a] = 1.0
        discrete_tree = _kruskal(graph, best)
        discrete_order = _dfs_order(graph, discrete_tree, probs)
        discrete = search.score_breakdown(graph, discrete_order, probs, cache,
                                          workers, rows, widths, params)["cost"]

        def order_from_tree(tree, rng):
            adj = {i: [] for i in range(graph.n)}
            for i, j in tree:
                adj[i].append(j)
                adj[j].append(i)
            root = int(rng.integers(graph.n))
            order, seen = [], set()

            def visit(u):
                seen.add(u)
                order.append(u)
                nbrs = list(adj[u])
                rng.shuffle(nbrs)
                for v in nbrs:
                    if v not in seen:
                        visit(v)

            visit(root)
            return order

        for temp in (0.5, 1.0, 2.0):
            costs, orders = [], set()
            for _ in range(out["samples"]):
                tree = sample_tree(graph, scores, temp, rng)
                order = order_from_tree(tree, rng)
                if len(order) != graph.n:
                    continue
                orders.add(tuple(order))
                costs.append(search.score_breakdown(graph, order, probs, cache,
                                                    workers, rows, widths, params)["cost"])
            expected = float(np.mean(costs))
            model_best = float(min(costs))
            out["cases"].append({"query": q, "temperature": temp,
                                 "model_best_cost": round(model_best, 2),
                                 "measured_best_order_cost": round(float(discrete), 2),
                                 "expected_cost": round(expected, 2),
                                 "gap": round(expected / model_best - 1, 4),
                                 "distinct_orders": len(orders),
                                 "min": round(float(min(costs)), 2),
                                 "max": round(float(max(costs)), 2)})
            print(out["cases"][-1], flush=True)
    (ROOT / "results/stage9/structure_relax.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
