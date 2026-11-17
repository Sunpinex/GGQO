#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 8：搭配基础估计器的原生规划器对照。"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo2 import estimator  # noqa: E402
from ggqo2.config import load_env  # noqa: E402
from ggqo2.db import run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
CASES = {
    3: ["customer", "orders", "lineitem"],
    10: ["customer", "orders", "lineitem", "nation"],
}


def leaves(node, out=None):
    out = [] if out is None else out
    if node.get("Relation Name"):
        out.append(node["Relation Name"])
    for c in node.get("Plans", []):
        leaves(c, out)
    return out


def joins(node, out=None):
    out = [] if out is None else out
    if "Join" in str(node.get("Node Type")):
        out.append(node)
    for c in node.get("Plans", []):
        joins(c, out)
    return out


def card(node):
    return float(node.get("Actual Rows", 0) or 0) * float(node.get("Actual Loops", 1) or 1)


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    params = json.loads((ROOT / "results/stage8/estimator.json").read_text())["params"]
    out = {"cases": []}
    for q, tables in CASES.items():
        idx = {t: i + 1 for i, t in enumerate(tables)}
        f = QUERY_DIR / f"tpch-{q}.sql"
        if not f.exists():
            f = QUERY_DIR / f"tpch-{q:02d}.sql"
        sql = f.read_text().strip().rstrip(";")

        cpu = run_psql(env, "tpch", base + ["SET pg_strom.enabled='off'",
                                            "SET max_parallel_workers_per_gather=0",
                                            f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                       timeout_s=240)
        plan = json.loads(cpu.out)[0]["Plan"]
        overrides, details = [], []
        for jn in joins(plan):
            kids = jn.get("Plans", [])
            if len(kids) != 2:
                continue
            names = {n for n in leaves(jn) if n in idx}
            ids = sorted(idx[n] for n in names)
            rec = {"join_type": jn["Node Type"],
                   "left_card": card(kids[0]), "right_card": card(kids[1]),
                   "equality": 1 if "Hash Cond" in jn else 0,
                   "left_width": kids[0].get("Plan Width", 0),
                   "right_width": kids[1].get("Plan Width", 0)}
            rows = max(1.0, estimator.predict_rows(params, rec))
            overrides.append(f"{','.join(str(i) for i in ids)}={rows:.0f}")
            details.append({"relids": ids, "rows": round(rows, 1),
                            "actual": round(card(jn), 1)})

        def run(extra):
            vals, root_cost, h = [], None, None
            for _ in range(2):
                res = run_psql(env, "tpch",
                               base + ["SET max_parallel_workers_per_gather=0",
                                       "SET pg_strom.model_costs='on'"] +
                               extra + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                               timeout_s=240)
                doc = json.loads(res.out)[0]
                vals.append(doc["Execution Time"])
                root_cost = doc["Plan"]["Total Cost"]
                h = hashlib.sha256(json.dumps(doc["Plan"], sort_keys=True).encode()).hexdigest()[:12]
            return {"ms": round(statistics.median(vals), 1), "cost": round(root_cost, 2),
                    "plan": h}

        native = run([])
        est = run([f"SET pg_strom.cardinality_override='{';'.join(overrides)}'"])
        out["cases"].append({"query": q, "overrides": overrides, "joins": details,
                             "native": native, "estimator": est,
                             "delta_pct": round((est["ms"] / native["ms"] - 1) * 100, 2),
                             "plan_changed": native["plan"] != est["plan"]})
        print(out["cases"][-1], flush=True)
    (ROOT / "results/stage8/native_compare.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
