#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 8：真实计划编码/解码一致性检查。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.representation import Solution, QueryGraph, decode  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
CASES = {
    3: (["customer", "orders", "lineitem"],
        {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey"}),
    5: (["customer", "orders", "lineitem", "supplier", "nation", "region"],
        {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey",
         (2, 3): "l_suppkey = s_suppkey", (0, 3): "c_nationkey = s_nationkey",
         (3, 4): "s_nationkey = n_nationkey", (4, 5): "n_regionkey = r_regionkey"}),
    10: (["customer", "orders", "lineitem", "nation"],
         {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey",
          (0, 3): "c_nationkey = n_nationkey"}),
    16: (["partsupp", "part"],
         {(0, 1): "ps_partkey = p_partkey"}),
}


def leaves(node, out=None):
    out = [] if out is None else out
    if node.get("Relation Name"):
        out.append(node["Relation Name"])
    for c in node.get("Plans", []):
        leaves(c, out)
    return out


def join_nodes(node, out=None):
    out = [] if out is None else out
    if "Join" in str(node.get("Node Type")) or node.get("Node Type") == "Nested Loop":
        out.append(node)
    for c in node.get("Plans", []):
        join_nodes(c, out)
    return out


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    prelude = base + ["SET pg_strom.enabled = 'off'",
                      "SET max_parallel_workers_per_gather = 0"]
    out = {"cases": []}
    for q, (relations, preds) in CASES.items():
        f = QUERY_DIR / f"tpch-{q}.sql"
        if not f.exists():
            f = QUERY_DIR / f"tpch-{q:02d}.sql"
        sql = f.read_text().strip().rstrip(";")
        res = run_psql(env, "tpch", prelude + [f"EXPLAIN (FORMAT JSON) {sql}"],
                       timeout_s=120)
        if res.rc != 0:
            out["cases"].append({"query": q, "error": res.err[:120]})
            continue
        plan = json.loads(res.out)[0]["Plan"]
        actual = leaves(plan)
        joins = join_nodes(plan)
        idx = {r: i for i, r in enumerate(relations)}
        n = len(relations)
        adj = np.zeros((n, n))
        for jn in joins:
            lf, rt = leaves(jn["Plans"][0]), leaves(jn["Plans"][1])
            if lf and rt and lf[-1] in idx and rt[0] in idx:
                a, b = idx[lf[-1]], idx[rt[0]]
                adj[a, b] = adj[b, a] = 2.0
        for (a, b) in preds:
            if adj[a, b] == 0:
                adj[a, b] = adj[b, a] = 0.5
        sol = Solution(
            adjacency=adj,
            device=np.full(n, -1.0),
            algo_gpu=np.tile([1.0, 0.0], (n, 1)),
            algo_cpu=np.tile([1.0, 0.0, 0.0], (n, 1)),
            direction=np.zeros(n),
            residency=np.ones(n),
            parallel=np.array([1.0, 0.0]),
        )
        got = decode(QueryGraph(relations, preds), sol)
        actual_edges = set()
        for jn in joins:
            lf, rt = leaves(jn["Plans"][0]), leaves(jn["Plans"][1])
            if lf and rt and lf[-1] in idx and rt[0] in idx:
                actual_edges.add(tuple(sorted((lf[-1], rt[0]))))
        decoded_edges = {tuple(sorted(e)) for e in got["tree"]}
        out["cases"].append({
            "query": q,
            "actual_order": actual,
            "decoded_order": got["order"],
            "order_match": actual == got["order"],
            "actual_edges": sorted(actual_edges),
            "decoded_edges": sorted(decoded_edges),
            "structural_match": actual_edges == decoded_edges,
            "join_count_actual": len(joins),
            "join_count_decoded": len(got["joins"]),
            "legal": got["legal"],
            "problems": got["problems"],
        })
        print(out["cases"][-1], flush=True)
    p = ROOT / "results/stage8"
    p.mkdir(parents=True, exist_ok=True)
    (p / "plan_consistency.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                            encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
