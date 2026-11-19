#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 8：把解码描述映射为 GUC 并执行，验证结果与可注入性。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.representation import (  # noqa: E402
    DecodeLimits, QueryGraph, Solution, decode, one_hot_tree,
)

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
GRAPHS = {
    3: (["customer", "orders", "lineitem"],
        {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey"}),
    5: (["customer", "orders", "lineitem", "supplier", "nation", "region"],
        {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey",
         (2, 3): "l_suppkey = s_suppkey", (0, 3): "c_nationkey = s_nationkey",
         (3, 4): "s_nationkey = n_nationkey", (4, 5): "n_regionkey = r_regionkey"}),
    10: (["customer", "orders", "lineitem", "nation"],
         {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey",
          (0, 3): "c_nationkey = n_nationkey"}),
}


def solution(graph):
    return Solution(
        adjacency=one_hot_tree(graph, [(i, i + 1) for i in range(graph.n - 1)]),
        device=np.full(graph.n, 1.0),
        algo_gpu=np.tile([1.0, 0.0], (graph.n, 1)),
        algo_cpu=np.tile([1.0, 0.0, 0.0], (graph.n, 1)),
        direction=np.zeros(graph.n),
        residency=np.ones(graph.n),
        parallel=np.array([0.0, 1.0]),
    )


def gucs_for(desc: dict, order_idx: list[int], graph: QueryGraph) -> list[str]:
    """把解码描述映射为设备、顺序、并行、缓存的 GUC。"""
    scan = ";".join(f"scan:{i + 1}={desc['devices'][r]}"
                    for i, r in enumerate(graph.relations))
    joins = []
    for pos in range(1, len(order_idx)):
        ids = ",".join(str(i + 1) for i in order_idx[:pos + 1])
        prefix_gpu = all(desc["devices"][graph.relations[k]] == "gpu"
                         for k in order_idx[:pos + 1])
        joins.append(f"join:{ids}={'gpu' if prefix_gpu else 'cpu'}")
    out = [f"SET pg_strom.device_map = '{scan + ';' + ';'.join(joins)}'",
           f"SET pg_strom.join_order = '{','.join(str(i + 1) for i in order_idx)}'",
           f"SET max_parallel_workers_per_gather = {desc['workers']}",
           "SET pg_strom.enable_gpucache = 'on'",
           "SET pg_strom.pinned_inner_buffer_threshold = '0'",
           "SET enable_mergejoin = 'off'",
           "SET enable_nestloop = 'off'"]
    builds = []
    for pos, join in enumerate(desc.get("joins", []), start=1):
        if join.get("build") == "inner":
            ids = ",".join(str(k + 1) for k in order_idx[:pos + 1])
            builds.append(f"{ids}={order_idx[pos] + 1}")
    out.append(f"SET pg_strom.join_build = '{';'.join(builds)}'")
    return out


def gpu_joins(plan):
    """列出各 GpuJoin 节点的探测侧关系与构建侧关系集合。"""
    out, stack = [], [plan]
    while stack:
        node = stack.pop()
        if any("GpuJoin buffer usage" in key for key in node):
            build, inner_stack = set(), list(node.get("Plans", []) or [])
            while inner_stack:
                child = inner_stack.pop()
                if child.get("Relation Name"):
                    build.add(child["Relation Name"])
                inner_stack.extend(child.get("Plans", []) or [])
            out.append({"probe": node.get("Relation Name"), "build": sorted(build)})
        stack.extend(node.get("Plans", []) or [])
    return out


def verify(plan, desc, graph):
    """核对实际计划的设备放置是否与解码描述一致。"""
    mismatches = []

    def walk(node, gpu_parent=False):
        keys = " ".join(k for k in node if isinstance(k, str))
        gpu = gpu_parent or "GPU" in keys or \
            str(node.get("Custom Plan Provider", "")).startswith("Gpu")
        rel = node.get("Relation Name")
        if rel in desc["devices"]:
            got = "gpu" if gpu else "cpu"
            if got != desc["devices"][rel]:
                mismatches.append(f"device:{rel}:{got}")
        ntype = node.get("Node Type")
        if ntype == "Merge Join" or ntype == "Nested Loop":
            mismatches.append(f"algorithm:{ntype}")
        for child in node.get("Plans", []):
            walk(child, gpu)

    walk(plan)
    return {"matched": not mismatches, "mismatches": mismatches}


def plan(env, sql, prelude):
    res = run_psql(env, "tpch", prelude + [f"EXPLAIN (FORMAT JSON) {sql}"], timeout_s=120)
    if res.rc != 0:
        raise RuntimeError(res.err[:160])
    return json.loads(res.out)[0]["Plan"]


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    out = {"cases": [], "limits": {"max_relations": 12, "max_candidates": 100000}}
    limits = DecodeLimits(max_relations=12, max_candidates=100000)
    for q, (relations, preds) in GRAPHS.items():
        graph = QueryGraph(relations, preds)
        desc = decode(graph, solution(graph), limits)
        if not desc["legal"]:
            out["cases"].append({"query": q, "rejected": desc["problems"],
                                 "executed": False})
            print(out["cases"][-1], flush=True)
            continue
        order_idx = [graph.relations.index(r) for r in desc["order"]]
        injected = plan(env, (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";"),
                        base + gucs_for(desc, order_idx, graph))
        sql = (QUERY_DIR / f"tpch-{q:02d}.sql").read_text().strip().rstrip(";")
        n0, h0, _ = result_digest(env, "tpch", sql, base)
        try:
            n1, h1, res = result_digest(env, "tpch", sql, base + gucs_for(desc, order_idx, graph))
            err = None
        except Exception as exc:
            n1 = h1 = None
            err = str(exc)[:160]
            res = None
        out["cases"].append({
            "query": q,
            "decoded_order": desc["order"],
            "decoded_devices": desc["devices"],
            "gucs": gucs_for(desc, order_idx, graph),
            "injected_plan_cost": round(injected["Total Cost"], 2),
            "verification": verify(injected, desc, graph),
            "native_rows": n0, "injected_rows": n1,
            "result_equal": h0 == h1 if h1 is not None else False,
            "injected_ms": round(res.elapsed_ms, 1) if res else None,
            "error": err,
        })
        print(out["cases"][-1], flush=True)

    bad = QueryGraph(GRAPHS[3][0], GRAPHS[3][1], join_types={(0, 1): "right"})
    bd = decode(bad, solution(bad), limits)
    big = QueryGraph([f"r{i}" for i in range(20)],
                     {(i, i + 1): "k = k" for i in range(19)})
    gd = decode(big, solution(big), limits)
    out["rejected_probe"] = {
        "right_join": {"legal": bd["legal"], "problems": bd["problems"],
                       "executed": False},
        "relation_cap": {"legal": gd["legal"], "problems": gd["problems"],
                         "executed": False},
    }

    p = ROOT / "results/stage8"
    p.mkdir(parents=True, exist_ok=True)
    (p / "inject_decode.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                          encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
