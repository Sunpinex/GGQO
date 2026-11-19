#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：搜索截断的模型代价遗憾。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo import search  # noqa: E402
from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402

CASES = {
    3: (["customer", "orders", "lineitem"], {(0, 1): "k", (1, 2): "k"}),
    5: (["customer", "orders", "lineitem", "supplier", "nation", "region"],
        {(0, 1): "k", (1, 2): "k", (2, 3): "k", (0, 3): "k", (3, 4): "k", (4, 5): "k"}),
    10: (["customer", "orders", "lineitem", "nation"],
         {(0, 1): "k", (1, 2): "k", (0, 3): "k"}),
    19: (["part", "lineitem"], {(0, 1): "k"}),
}
ITERS = [10, 20, 40, 80]


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    out = {"cases": []}
    for q, (tables, preds) in CASES.items():
        graph = QueryGraph(tables, preds)
        rows = {t: int(run_psql(env, "tpch", [f"SELECT count(*) FROM {t}"]).out.strip())
                for t in tables}
        widths = {}
        for t in tables:
            widths[t] = int(run_psql(env, "tpch",
                ["SELECT coalesce(max(avg_width), 16) FROM pg_stats "
                 f"WHERE tablename = '{t}'"]).out.strip() or 16)
        costs = {}
        for it in ITERS:
            res = search.joint_search(graph, rows, widths, params, iters=it)
            costs[it] = round(float(res["discrete_cost"]), 2)
        full = min(costs.values())
        rec = {"query": q, "costs": costs,
               "regret_pct": {str(k): round((v / full - 1) * 100, 2)
                              for k, v in costs.items()}}
        out["cases"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    (ROOT / "results/stage11/truncation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
