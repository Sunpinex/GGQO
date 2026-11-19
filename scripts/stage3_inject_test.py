#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 3：最小注入能力验证（设备约束、融合门控、恢复原生）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import explain_json  # noqa: E402
from ggqo.plan import node_records, summarize  # noqa: E402

QUERIES = {
    "q1_scan": (
        "SELECT count(*) AS n FROM lineitem "
        "WHERE l_shipdate > DATE '1995-01-01' AND l_shipdate < DATE '1995-02-01'",
        "lineitem",
    ),
    "q2_join2": (
        "SELECT count(*) AS n FROM lineitem JOIN orders ON l_orderkey = o_orderkey "
        "WHERE o_orderdate < DATE '1995-03-15'",
        "lineitem",
    ),
    "q3_join3": (
        "SELECT count(*) AS n FROM customer "
        "JOIN orders ON c_custkey = o_custkey "
        "JOIN lineitem ON l_orderkey = o_orderkey "
        "WHERE o_orderdate < DATE '1995-03-15' AND l_shipdate > DATE '1995-03-15'",
        "customer",
    ),
}

CASES = {
    "native": {"prelude": [], "expect": "ok"},
    "force_cpu": {"prelude": ["SET pg_strom.force_device = 'cpu'"], "expect": "cpu"},
    "force_gpu": {"prelude": ["SET pg_strom.force_device = 'gpu'"], "expect": "gpu"},
    "map_scan1_cpu": {"prelude": ["SET pg_strom.device_map = 'scan:1=cpu'"], "expect": "rel1_cpu"},
}


def run_case(env, sql: str, prelude: list[str]) -> dict:
    doc, _ = explain_json(env, "tpch", sql, ["SET statement_timeout = '120s'"] + prelude)
    root = doc["Plan"]
    summary = summarize(root)
    nodes = node_records(root)
    return {
        "plan_sha256": summary["plan_sha256"],
        "gpu_nodes": summary["gpu_nodes"],
        "providers": summary["gpu_providers"],
        "workers": summary["workers_launched"],
        "root_total_cost": root.get("Total Cost"),
        "cost_ok": (root.get("Total Cost") or 0) < 1e9,
        "nodes": nodes,
        "execution_ms": doc.get("Execution Time"),
    }


def rel_device(nodes: list[dict], rel: str) -> str:
    devs = sorted({n["device"] for n in nodes if n["relation"] == rel})
    return ",".join(devs) if devs else "none"


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    out = ROOT / "results" / "stage3" / "injection_tests.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    native_hash = {}
    for qid, (sql, rel1) in QUERIES.items():
        for case, spec in CASES.items():
            res = run_case(env, sql, spec["prelude"])
            if case == "native":
                native_hash[qid] = res["plan_sha256"]
                passed = res["cost_ok"]
            elif spec["expect"] == "cpu":
                passed = res["gpu_nodes"] == 0 and res["cost_ok"]
            elif spec["expect"] == "gpu":
                passed = res["gpu_nodes"] >= 1 and res["cost_ok"]
            elif spec["expect"] == "rel1_cpu":
                passed = rel_device(res["nodes"], rel1) == "cpu" and res["cost_ok"]
            else:
                passed = False
            rows.append({
                "query": qid, "case": case, "pass": passed,
                "gpu_nodes": res["gpu_nodes"], "providers": res["providers"],
                "workers": res["workers"], "root_total_cost": res["root_total_cost"],
                "rel1": rel1, "rel1_device": rel_device(res["nodes"], rel1),
                "plan": res["plan_sha256"][:12], "exec_ms": res["execution_ms"],
            })

    # 融合门控：q2 关融合 + 强制 GPU
    sql2 = QUERIES["q2_join2"][0]
    fused = run_case(env, sql2, ["SET pg_strom.enable_fusion = off",
                                 "SET pg_strom.force_device = 'gpu'"])
    fusion_pass = ("GpuPreAgg" not in fused["providers"]
                   and fused["gpu_nodes"] >= 1 and fused["cost_ok"])
    rows.append({
        "query": "q2_join2", "case": "fusion_off_force_gpu", "pass": fusion_pass,
        "gpu_nodes": fused["gpu_nodes"], "providers": fused["providers"],
        "workers": fused["workers"], "root_total_cost": fused["root_total_cost"],
        "rel1": "lineitem", "rel1_device": rel_device(fused["nodes"], "lineitem"),
        "plan": fused["plan_sha256"][:12], "exec_ms": fused["execution_ms"],
    })

    # 恢复原生：再次 native，计划指纹应与初始一致
    for qid, (sql, rel1) in QUERIES.items():
        res = run_case(env, sql, [])
        rows.append({
            "query": qid, "case": "native_repeat",
            "pass": res["plan_sha256"] == native_hash[qid] and res["cost_ok"],
            "gpu_nodes": res["gpu_nodes"], "providers": res["providers"],
            "workers": res["workers"], "root_total_cost": res["root_total_cost"],
            "rel1": rel1, "rel1_device": rel_device(res["nodes"], rel1),
            "plan": res["plan_sha256"][:12], "exec_ms": res["execution_ms"],
        })

    attempts = len(rows)
    passed = sum(1 for r in rows if r["pass"])
    summary = {"attempts": attempts, "passed": passed,
               "pass_rate": round(passed / attempts, 4), "rows": rows}
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    print(f"attempts={attempts} passed={passed} rate={passed/attempts:.3f}")
    for r in rows:
        print(f"{r['query']:10s} {r['case']:20s} pass={str(r['pass']):5s} "
              f"gpu={r['gpu_nodes']} workers={r['workers']} rel1={r['rel1_device']:5s} "
              f"cost={r['root_total_cost']} plan={r['plan']}")
    print("written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
