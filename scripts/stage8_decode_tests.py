#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 8：解码与合法性测试。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo2.representation import (  # noqa: E402
    CPU_ALGOS, GPU_ALGOS, QueryGraph, Solution, decode, one_hot_tree,
)

CASES = [
    ("q6", ["lineitem"], {}, [0, 0]),
    ("q3", ["customer", "orders", "lineitem"],
     {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey"}, [0, 1, 2]),
    ("q5", ["customer", "orders", "lineitem", "supplier", "nation", "region"],
     {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey",
      (2, 3): "l_suppkey = s_suppkey", (2, 4): "l_nationkey = n_nationkey",
      (4, 5): "n_regionkey = r_regionkey"}, [0, 1, 2, 3, 4, 5]),
    ("q10", ["customer", "orders", "lineitem", "nation"],
     {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey",
      (0, 3): "c_nationkey = n_nationkey"}, [0, 1, 2, 3]),
    ("q16", ["partsupp", "part", "supplier"],
     {(0, 1): "ps_partkey = p_partkey", (0, 2): "ps_suppkey = s_suppkey"}, [0, 1, 2]),
]


def build_solution(graph: QueryGraph, all_gpu=True, illegal=False):
    tree = [(i, i + 1) for i in range(graph.n - 1)]
    adj = one_hot_tree(graph, tree)
    device = np.full(graph.n, 1.0 if all_gpu else -1.0)
    if illegal:
        device[0] = -1.0  # 第一个关系 CPU，后续 GPU
    return Solution(
        adjacency=adj,
        device=device,
        algo_gpu=np.tile(np.array([1.0, 0.0]), (graph.n, 1)),
        algo_cpu=np.tile(np.array([1.0, 0.0, 0.0]), (graph.n, 1)),
        direction=np.zeros(graph.n),
        residency=np.ones(graph.n),
        parallel=np.array([0.0, 1.0]),
    )


def main() -> int:
    out = {"cases": []}
    for name, relations, preds, _order in CASES:
        graph = QueryGraph(relations=relations, predicates=preds)
        sol = build_solution(graph)
        got = decode(graph, sol)
        rec = {"name": name, **got}
        if len(relations) > 1:
            bad = decode(graph, build_solution(graph, illegal=True))
            rec["illegal_probe"] = {"legal": bad["legal"],
                                    "problems": bad["problems"]}
        out["cases"].append(rec)
        print(name, got["order"], got["legal"], got["workers"], flush=True)
    p = ROOT / "results/stage8"
    p.mkdir(parents=True, exist_ok=True)
    (p / "decode_tests.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                         encoding="utf-8")
    print("written", p / "decode_tests.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
