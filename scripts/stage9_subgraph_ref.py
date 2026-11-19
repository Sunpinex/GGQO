#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9 补充：小子图参照比较（q3、q10 的穷举候选域）。

穷举域：全部合法连接顺序 × 设备 0/1 × 缓存开/关 × 并行度 0/2；
不含方向、融合、Pinned 与 4 worker（系统域更大，比较时注明）。
结果：results/stage9/subgraph_ref.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stage9_coverage import CASES  # noqa: E402

from ggqo import search  # noqa: E402
from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402


def main() -> int:
    env = load_env(ROOT / "configs/server.yaml")
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    system = json.loads((ROOT / "results/stage9/system_run.json").read_text())
    model = {c["query"]: c["model_cost_ms"] for c in system["cases"]}
    out = {"note": "穷举域不含方向、融合、Pinned 与 4 worker；系统域更大",
           "cases": []}
    for q in (3, 10):
        tables, preds = CASES[q]
        graph = QueryGraph(tables, preds)
        rows = {t: int(run_psql(env, "tpch", [f"SELECT count(*) FROM {t}"]).out.strip())
                for t in tables}
        widths = {}
        for t in tables:
            widths[t] = int(run_psql(env, "tpch",
                ["SELECT coalesce(max(avg_width), 16) FROM pg_stats "
                 f"WHERE tablename = '{t}'"]).out.strip() or 16)
        best, count, desc = search.exhaustive(graph, rows, widths, params)
        record = {"query": q, "exhaustive_cost_ms": round(best, 2),
                  "candidates": count,
                  "system_model_cost_ms": model.get(q),
                  "system_over_exhaustive": (round(model[q] / best - 1, 4)
                                             if model.get(q) else None),
                  "exhaustive_order": desc["order"] if desc else None,
                  "exhaustive_devices": desc["devices"] if desc else None,
                  "exhaustive_workers": desc["workers"] if desc else None}
        out["cases"].append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    (ROOT / "results/stage9").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/stage9/subgraph_ref.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
