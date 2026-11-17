#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 7：统一注入入口（宿主侧模型定价版）。

同一并行度下比较原生代价与模型代价，记录计划、耗时与回退。
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo2.config import load_env  # noqa: E402
from ggqo2.costmodel import MODEL_VERSION, parallel_workers  # noqa: E402
from ggqo2.db import run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
TABLES = ["region", "nation", "supplier", "customer", "part", "partsupp", "orders", "lineitem"]


def tables_of(sql: str) -> list[str]:
    low = sql.lower()
    found = sorted(((low.find(t), t) for t in TABLES if low.find(t) >= 0))
    return [t for _pos, t in found]


def gpu_count(node) -> int:
    n = 1 if "GPU" in " ".join(k for k in node if isinstance(k, str)) else 0
    return n + sum(gpu_count(c) for c in node.get("Plans", []))


def run(env, sql, prelude, workers, model, reps):
    stmts = list(prelude) + [f"SET max_parallel_workers_per_gather = {workers}"]
    if model:
        stmts.append("SET pg_strom.model_costs = 'on'")
    times, plan = [], None
    for _ in range(reps):
        res = run_psql(env, "tpch", stmts + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                       timeout_s=240)
        if res.rc != 0:
            raise RuntimeError(res.err.strip()[:160])
        doc = json.loads(res.out)[0]
        times.append(doc["Execution Time"])
        plan = doc["Plan"]
    return {"ms": round(statistics.median(times), 1),
            "cost": round(plan["Total Cost"], 2),
            "gpu_nodes": gpu_count(plan)}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="1,3,4,5,6,7,8,9,10,11,12,13,14,15,16,19,22")
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]

    out = {"model_version": MODEL_VERSION, "reps": args.reps, "runs": []}
    for q in [int(x) for x in args.queries.split(",")]:
        f = QUERY_DIR / f"tpch-{q}.sql"
        if not f.exists():
            f = QUERY_DIR / f"tpch-{q:02d}.sql"
        if not f.exists():
            continue
        sql = f.read_text().strip().rstrip(";")
        tabs = tables_of(sql)
        rows = {t: int(run_psql(env, "tpch", [f"SELECT count(*) FROM {t}"]).out.strip())
                for t in tabs}
        workers = parallel_workers(max(rows.values()))
        rec = {"query": q, "tables": tabs, "workers": workers}
        try:
            native = run(env, sql, base, workers, False, args.reps)
            model = run(env, sql, base, workers, True, args.reps)
            rec.update({"native": native, "model": model,
                        "delta_pct": round((model["ms"] / native["ms"] - 1) * 100, 2),
                        "plan_changed": native["gpu_nodes"] != model["gpu_nodes"]})
        except Exception as exc:
            rec["fallback"] = str(exc)[:160]
            try:
                rec["native"] = run(env, sql, base, workers, False, args.reps)
            except Exception as exc2:
                rec["error"] = str(exc2)[:160]
        out["runs"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    ok = [r for r in out["runs"] if "model" in r]
    fb = [r for r in out["runs"] if "fallback" in r]
    out["summary"] = {
        "n": len(out["runs"]), "compared": len(ok), "fallback": len(fb),
        "fallback_rate": round(len(fb) / max(1, len(out["runs"])), 3),
        "median_delta_pct": round(statistics.median([r["delta_pct"] for r in ok]), 2) if ok else None,
        "plan_changed": sum(1 for r in ok if r["plan_changed"]),
    }
    print(json.dumps(out["summary"], ensure_ascii=False, indent=1))
    p = ROOT / "results/stage7"
    p.mkdir(parents=True, exist_ok=True)
    (p / "entry_runs.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                       encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
