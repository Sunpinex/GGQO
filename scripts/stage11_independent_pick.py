#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：挑选未使用过的 TPC-DS 查询作为独立测试集候选。

条件：未被 31 条简单集使用；连接图连通；PostgreSQL 可执行；全 GPU 强制下游计划含 GPU 节点。
结果：results/stage11/independent_candidates.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/home/xsy/GGQO/repo")
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

SRC = Path(__file__).resolve().parent.parent / "data" / "tpcds_queries"
inv = json.loads((ROOT / "results/exp6_independent/tpcds_inventory.json").read_text())
used = {c["query"] for c in inv["cases"] if c["status"] == "simple"}
graphs = json.loads((ROOT / "results/exp6_independent/tpcds_graphs.json").read_text())["graphs"]


def connected(tables, preds):
    if not tables:
        return False
    seen = {0}
    changed = True
    while changed:
        changed = False
        for key in preds:
            a, b = (int(x) for x in key.split(","))
            if a in seen and b not in seen:
                seen.add(b)
                changed = True
            elif b in seen and a not in seen:
                seen.add(a)
                changed = True
    return len(seen) == len(tables)


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    out = {"used": sorted(used), "candidates": []}
    for i in range(1, 100):
        name = f"query{i}"
        if name in used:
            continue
        path = SRC / f"{name}.sql"
        if not path.exists():
            continue
        g = graphs.get(name, {})
        if "tables" not in g:
            continue
        if not connected(g["tables"], g["preds"]):
            continue
        sql = path.read_text().strip().rstrip(";")
        res = run_psql(env, "tpcds", ["SET statement_timeout='30s'",
                                      "SET pg_strom.force_device = 'gpu'",
                                      f"EXPLAIN (FORMAT JSON) {sql}"], timeout_s=60)
        if res.rc != 0:
            continue
        plan = json.loads(res.out)[0]["Plan"]
        gpu = json.dumps(plan).count("Gpu")
        if gpu == 0:
            continue
        out["candidates"].append({"query": name, "tables": len(g["tables"]),
                                  "gpu_nodes": gpu})
    print(json.dumps(out, ensure_ascii=False, indent=1)[:1200])
    (ROOT / "results/exp6_independent/independent_candidates.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
