#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 8：解码、合法性、上限与温度采样测试。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.representation import (  # noqa: E402
    CPU_ALGOS, GPU_ALGOS, DecodeLimits, QueryGraph, Solution, decode,
    one_hot_tree, sample_tree,
)

CASES = [
    ("q6", ["lineitem"], {}, [0]),
    ("q3", ["customer", "orders", "lineitem"],
     {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey"}, [0, 1, 2]),
    ("q5", ["customer", "orders", "lineitem", "supplier", "nation", "region"],
     {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey",
      (2, 3): "l_suppkey = s_suppkey", (0, 3): "c_nationkey = s_nationkey",
      (3, 4): "s_nationkey = n_nationkey", (4, 5): "n_regionkey = r_regionkey"},
     [0, 1, 2, 3, 4, 5]),
    ("q10", ["customer", "orders", "lineitem", "nation"],
     {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey",
      (0, 3): "c_nationkey = n_nationkey"}, [0, 1, 2, 3]),
    ("q16", ["partsupp", "part", "supplier"],
     {(0, 1): "ps_partkey = p_partkey", (0, 2): "ps_suppkey = s_suppkey"}, [0, 1, 2]),
]


def generic_solution(n, gpu=True, illegal=False):
    device = np.full(n, 1.0 if gpu else -1.0)
    if illegal and n > 1:
        device[0] = -1.0
    return Solution(
        adjacency=np.zeros((n, n)),
        device=device,
        algo_gpu=np.tile(np.array([1.0, 0.0]), (n, 1)),
        algo_cpu=np.tile(np.array([1.0, 0.0, 0.0]), (n, 1)),
        direction=np.zeros(n),
        residency=np.ones(n),
        parallel=np.array([0.0, 1.0]),
    )


def build_solution(graph: QueryGraph, all_gpu=True, illegal=False):
    sol = generic_solution(graph.n, all_gpu, illegal)
    sol.adjacency = one_hot_tree(graph, [(i, i + 1) for i in range(graph.n - 1)])
    return sol


def main() -> int:
    out = {"cases": []}
    for name, relations, preds, _order in CASES:
        graph = QueryGraph(relations=relations, predicates=preds)
        got = decode(graph, build_solution(graph))
        rec = {"name": name, **got}
        if len(relations) > 1:
            bad = decode(graph, build_solution(graph, illegal=True))
            rec["illegal_probe"] = {"legal": bad["legal"], "problems": bad["problems"]}
        out["cases"].append(rec)
        print(name, got["order"], got["legal"], flush=True)

    limits = DecodeLimits(max_relations=12, max_candidates=100000)
    chain = QueryGraph([f"r{i}" for i in range(20)],
                       {(i, i + 1): "k = k" for i in range(19)})
    cap_rel = decode(chain, generic_solution(20), limits)
    complete = QueryGraph([f"c{i}" for i in range(8)],
                          {(i, j): "k = k" for i in range(8) for j in range(i + 1, 8)})
    cap_cand = decode(complete, generic_solution(8), limits)
    out["caps"] = {
        "relation_probe": {"problems": cap_rel["problems"],
                           "candidates": cap_rel["candidates_estimate"]},
        "candidate_probe": {"problems": cap_cand["problems"],
                            "candidates": cap_cand["candidates_estimate"]},
    }

    graph3 = QueryGraph(["a", "b", "c"],
                        {(0, 1): "a = b", (1, 2): "b = c", (0, 2): "a = c"})
    adj = np.zeros((3, 3))
    adj[0, 1] = adj[1, 0] = 5.0
    adj[1, 2] = adj[2, 1] = 1.0
    adj[0, 2] = adj[2, 0] = 0.0
    rng = np.random.default_rng(0)
    sampling = {}
    for temp in (0.01, 2.0):
        counts = {"01": 0, "12": 0, "02": 0}
        for _ in range(400):
            tree = {tuple(sorted(e)) for e in sample_tree(graph3, adj, temp, rng)}
            for key in counts:
                if tuple(int(x) for x in key) in tree:
                    counts[key] += 1
        sampling[str(temp)] = {k: round(v / 400, 3) for k, v in counts.items()}
    out["sampling"] = sampling

    g3 = QueryGraph(CASES[1][1], CASES[1][2])
    right = QueryGraph(CASES[1][1], CASES[1][2], join_types={(0, 1): "right"})
    outer = QueryGraph(CASES[1][1], CASES[1][2], outer_refs=[2])
    left = QueryGraph(CASES[1][1], CASES[1][2], join_types={(0, 1): "left"})
    left_ok = decode(left, build_solution(left))
    left_bad_sol = build_solution(left)
    left_bad_sol.direction[1] = 1.0
    left_bad = decode(left, left_bad_sol)
    out["join_semantics"] = {
        "right": {"legal": decode(right, build_solution(right))["legal"],
                  "problems": decode(right, build_solution(right))["problems"]},
        "outer_ref": {"legal": decode(outer, build_solution(outer))["legal"],
                      "problems": decode(outer, build_solution(outer))["problems"]},
        "left": {"legal": left_ok["legal"], "problems": left_ok["problems"]},
        "swap": {"legal": left_bad["legal"], "problems": left_bad["problems"]},
    }

    algo_nest = build_solution(g3)
    algo_nest.algo_gpu = np.tile(np.array([0.0, 1.0]), (3, 1))
    algo_merge = build_solution(g3)
    algo_merge.device = np.full(3, -1.0)
    algo_merge.algo_cpu = np.tile(np.array([0.0, 1.0, 0.0]), (3, 1))
    out["algorithm_semantics"] = {
        "gpu_nestloop": {"legal": decode(g3, algo_nest)["legal"],
                         "problems": decode(g3, algo_nest)["problems"]},
        "cpu_merge": {"legal": decode(g3, algo_merge)["legal"],
                      "problems": decode(g3, algo_merge)["problems"]},
    }
    subplan = QueryGraph(CASES[1][1], CASES[1][2], subplan_relations=[0])
    out["subplan"] = {"legal": decode(subplan, build_solution(subplan))["legal"],
                      "problems": decode(subplan, build_solution(subplan))["problems"]}

    print(json.dumps({k: out[k] for k in ("caps", "sampling", "join_semantics",
                                          "algorithm_semantics")},
                     ensure_ascii=False, indent=1))
    p = ROOT / "results/stage8"
    p.mkdir(parents=True, exist_ok=True)
    (p / "decode_tests.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                         encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
