#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 8：梯度检查（直接代价梯度与经估计器梯度）。"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo import estimator  # noqa: E402
from ggqo.costmodel import join_ms  # noqa: E402
from ggqo.representation import QueryGraph, decode, one_hot_tree, Solution  # noqa: E402


def main() -> int:
    payload = json.loads((ROOT / "results/stage8/estimator.json").read_text())
    params = payload["params"]
    rec = json.loads((ROOT / "results/stage8/cardinality.jsonl").read_text().splitlines()[0])
    phi = estimator.featurize(rec)
    w = np.array(params["weights"])

    def cost_from_rows(rows):
        return join_ms(max(1.0, rows) * 32)

    pred = estimator.predict_rows(params, rec)
    z = float(w @ phi)
    dcost_drows = (cost_from_rows(pred * 1.01) - cost_from_rows(pred * 0.99)) / (0.02 * pred)
    analytic = np.array([dcost_drows * math.exp(z) * phi[i] for i in range(len(w))])

    eps = 1e-4
    numeric = []
    for i in range(len(w)):
        up = w.copy(); up[i] += eps
        dn = w.copy(); dn[i] -= eps
        cu = cost_from_rows(math.expm1(float(up @ phi)))
        cd = cost_from_rows(math.expm1(float(dn @ phi)))
        numeric.append((cu - cd) / (2 * eps))
    numeric = np.array(numeric)
    rel = np.abs(analytic - numeric) / np.maximum(1e-9, np.abs(analytic) + np.abs(numeric))

    graph = QueryGraph(["a", "b", "c"],
                       {(0, 1): "a = b", (1, 2): "b = c", (0, 2): "a = c"})
    sol = Solution(
        adjacency=np.array([[0, 2.0, 0.0], [2.0, 0, 2.0], [0.0, 2.0, 0]]),
        device=np.full(3, -1.0),
        algo_gpu=np.tile([1.0, 0.0], (3, 1)),
        algo_cpu=np.tile([1.0, 0.0, 0.0], (3, 1)),
        direction=np.zeros(3), residency=np.ones(3),
        parallel=np.array([1.0, 0.0]))
    orders = []
    trees = []
    for weight in (-3.0, -1.0, 1.0, 3.0):
        adj = sol.adjacency.copy()
        adj[0, 2] = adj[2, 0] = weight
        s = Solution(adj, sol.device, sol.algo_gpu, sol.algo_cpu, sol.direction,
                     sol.residency, sol.parallel)
        got = decode(graph, s)
        orders.append(got["order"])
        trees.append(got["tree"])
    structural_change = len({tuple(sorted(tuple(sorted(e)) for e in t)) for t in trees}) > 1

    out = {
        "predicted_rows": round(pred, 2),
        "dcost_drows_ms_per_row": round(dcost_drows, 9),
        "grad_norm_analytic": round(float(np.linalg.norm(analytic)), 6),
        "grad_norm_numeric": round(float(np.linalg.norm(numeric)), 6),
        "chain_rule_max_rel_diff": round(float(rel.max()), 6),
        "chain_rule_finite": bool(np.all(np.isfinite(analytic))),
        "structural_gradient": {
            "orders_for_weight": orders,
            "trees_for_weight": trees,
            "tree_changes": structural_change,
            "note": "邻接分数改变会跳变生成树，梯度几乎处处为零，搜索需 straight-through 或采样",
        },
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (ROOT / "results/stage8/gradient.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
