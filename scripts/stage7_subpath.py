#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 7：子路径代价一致性检查。

比较原生代价与模型代价两份计划：结构相同时，非 GPU 节点代价必须不变。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
QUERIES = [6, 16, 22]


def plan(env, sql, prelude, model):
    stmts = list(prelude) + ["SET max_parallel_workers_per_gather = 0"]
    if model:
        stmts.append("SET pg_strom.model_costs = 'on'")
    stmts.append(f"EXPLAIN (FORMAT JSON) {sql}")
    res = run_psql(env, "tpch", stmts, timeout_s=120)
    if res.rc != 0:
        raise RuntimeError(res.err[:120])
    return json.loads(res.out)[0]["Plan"]


def walk(node, path="root", acc=None):
    acc = [] if acc is None else acc
    gpu = "GPU" in " ".join(k for k in node if isinstance(k, str))
    acc.append({"path": path, "type": node.get("Node Type"), "gpu": gpu,
                "startup": node.get("Startup Cost"), "total": node.get("Total Cost")})
    for i, ch in enumerate(node.get("Plans", [])):
        walk(ch, f"{path}.{i}", acc)
    return acc


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    out = {"queries": []}
    for q in QUERIES:
        f = QUERY_DIR / f"tpch-{q}.sql"
        if not f.exists():
            f = QUERY_DIR / f"tpch-{q:02d}.sql"
        sql = f.read_text().strip().rstrip(";")
        a = walk(plan(env, sql, base, False))
        b = walk(plan(env, sql, base, True))
        same = [x["path"] for x in a] == [y["path"] for y in b]
        diffs = []
        if same:
            gpu_paths = [x["path"] for x in a if x["gpu"]]
            for x, y in zip(a, b):
                if x["type"] != y["type"]:
                    diffs.append({"path": x["path"], "kind": "type",
                                  "native": x["type"], "model": y["type"]})
                elif not x["gpu"]:
                    ancestor = any(g.startswith(x["path"] + ".") for g in gpu_paths)
                    if not ancestor and abs((x["total"] or 0) - (y["total"] or 0)) > 1e-6:
                        diffs.append({"path": x["path"], "kind": "cost",
                                      "native": x["total"], "model": y["total"]})
        out["queries"].append({"query": q, "same_structure": same,
                               "non_gpu_diffs": diffs})
        print({"query": q, "same_structure": same, "non_gpu_diffs": len(diffs)})
    json.dump(out, open(ROOT / "results/exp3_injection/subpath.json", "w"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
