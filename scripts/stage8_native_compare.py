#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 8：不依赖实际计划特征的估计器基数对照。"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo import estimator  # noqa: E402
from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
CASES = {
    3: ["customer", "orders", "lineitem"],
    5: ["customer", "orders", "lineitem", "supplier", "nation", "region"],
    10: ["customer", "orders", "lineitem", "nation"],
}


def table_stats(env, table):
    res = run_psql(env, "tpch", [
        f"SELECT count(*) FROM {table}",
        "SELECT coalesce(max(avg_width), 16) FROM pg_stats "
        f"WHERE tablename = '{table}'",
    ], timeout_s=120)
    rows, width = res.out.strip().splitlines()[-2:]
    return int(rows), int(width)


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    out = {"cases": []}
    for q, tables in CASES.items():
        rows = {}
        widths = {}
        for t in tables:
            rows[t], widths[t] = table_stats(env, t)
        left_rows = float(rows[tables[0]])
        left_width = widths[tables[0]]
        overrides = []
        for i, t in enumerate(tables[1:], start=1):
            rec = {"join_type": "Hash Join",
                   "left_card": left_rows, "right_card": float(rows[t]),
                   "equality": 1,
                   "left_width": left_width, "right_width": widths[t]}
            pred = max(1.0, estimator.predict_rows(params, rec))
            overrides.append(f"{','.join(str(k + 1) for k in range(i + 1))}={pred:.0f}")
            left_rows, left_width = pred, widths[t]

        f = QUERY_DIR / f"tpch-{q:02d}.sql"
        sql = f.read_text().strip().rstrip(";")

        def run(extra):
            vals, cost, h = [], None, None
            for _ in range(2):
                res = run_psql(env, "tpch",
                               base + ["SET max_parallel_workers_per_gather=0",
                                       "SET pg_strom.model_costs='on'"] + extra +
                               [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                               timeout_s=240)
                if res.rc != 0:
                    raise RuntimeError(res.err[:160])
                doc = json.loads(res.out)[0]
                vals.append(doc["Execution Time"])
                cost = doc["Plan"]["Total Cost"]
                h = hashlib.sha256(json.dumps(doc["Plan"], sort_keys=True).encode()).hexdigest()[:12]
            return {"ms": round(statistics.median(vals), 1), "cost": round(cost, 2), "plan": h}

        native = run([])
        est = run([f"SET pg_strom.cardinality_override='{';'.join(overrides)}'"])
        out["cases"].append({"query": q, "overrides": overrides,
                             "native": native, "estimator": est,
                             "delta_pct": round((est["ms"] / native["ms"] - 1) * 100, 2),
                             "plan_changed": native["plan"] != est["plan"]})
        print(out["cases"][-1], flush=True)
    (ROOT / "results/stage8/native_compare.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
