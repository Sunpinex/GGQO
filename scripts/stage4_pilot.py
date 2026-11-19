#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 4：先导实验（方向信号 + 联合间隙 + 强解耦基线）。"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stage4_smoke import QUERIES, load_sql  # noqa: E402

from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.plan import summarize  # noqa: E402

TIER = {"ds_q77": "structure", "ds_q72": "structure", "ds_q29": "structure",
        "T01": "transfer", "T02": "transfer", "T03": "transfer",
        "M01": "memory", "M02": "memory"}

BASELINE_MODES = {
    "cpu": ["SET pg_strom.force_device = 'cpu'"],
    "gpu": ["SET pg_strom.force_device = 'gpu'"],
    "map_scan1_cpu": ["SET pg_strom.device_map = 'scan:1=cpu'"],
    "par_off": ["SET max_parallel_workers_per_gather = 0"],
}

CANDIDATES = {
    "stock": [],
    "force_cpu": ["SET pg_strom.force_device = 'cpu'"],
    "force_gpu": ["SET pg_strom.force_device = 'gpu'"],
    "map_scan1_cpu": ["SET pg_strom.device_map = 'scan:1=cpu'"],
    "fusion_off": ["SET pg_strom.enable_fusion = off"],
    "par_off": ["SET max_parallel_workers_per_gather = 0"],
    "par_on": ["SET max_parallel_workers_per_gather = 2",
               "SET parallel_setup_cost = 0", "SET parallel_tuple_cost = 0"],
}


def run(env, q, prelude):
    sql = load_sql(q)
    stmt = f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"
    res = run_psql(env, q["db"], ["SET statement_timeout = '300s'"] + prelude + [stmt],
                   timeout_s=330)
    if res.rc != 0:
        return {"status": "error", "error": res.err.strip()[:150]}
    doc = json.loads(res.out)[0]
    s = summarize(doc["Plan"])
    return {"status": "ok", "ms": doc.get("Execution Time"),
            "plan": s["plan_sha256"][:12], "gpu": s["gpu_nodes"],
            "workers": s["workers_launched"]}


def med(rows):
    vals = [r["ms"] for r in rows if r.get("status") == "ok"]
    return statistics.median(vals) if vals else None


def measure(env, q, prelude, reps=2):
    return [run(env, q, prelude) for _ in range(reps)]


def cosine(a, b):
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    summary = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    best_name = summary["best_config"]
    best_gucs = summary["configs"][best_name]
    tuned_prelude = [f"SET {k} = {v}" for k, v in best_gucs.items()]

    out = ROOT / "results" / "stage4" / "pilot.json"
    qmap = {q["id"]: q for q in QUERIES}
    rows = []

    for q in QUERIES:
        qid = q["id"]
        native = med(measure(env, q, tuned_prelude, reps=3))

        baseline = {}
        base_err = {}
        for name, prelude in BASELINE_MODES.items():
            rows_b = measure(env, q, prelude, reps=2)
            ok_b = [r["ms"] for r in rows_b if r.get("status") == "ok"]
            baseline[name] = statistics.median(ok_b) if ok_b else None
            if not ok_b:
                base_err[name] = rows_b[0].get("error") if rows_b else "no rows"
        base_valid = {k: v for k, v in baseline.items() if v is not None}
        if base_valid:
            base_name = min(base_valid, key=lambda k: base_valid[k])
            base_ms = base_valid[base_name]
        else:
            base_name, base_ms = None, None

        cand = {}
        cand_err = {}
        for name, prelude in CANDIDATES.items():
            rows_c = measure(env, q, prelude, reps=2)
            ok_c = [r["ms"] for r in rows_c if r.get("status") == "ok"]
            cand[name] = statistics.median(ok_c) if ok_c else None
            if not ok_c:
                cand_err[name] = rows_c[0].get("error") if rows_c else "no rows"
        cand_valid = {k: v for k, v in cand.items() if v is not None}
        if cand_valid:
            off_name = min(cand_valid, key=lambda k: cand_valid[k])
            off_ms = cand_valid[off_name]
        else:
            off_name, off_ms = None, None

        gap = 1.0 - off_ms / native if native and off_ms else None
        rows.append({
            "query": qid, "tier": TIER[qid],
            "native_tuned_ms": native, "tuned_config": best_name,
            "baseline": {k: v for k, v in baseline.items()},
            "baseline_errors": base_err,
            "best_baseline": base_name, "best_baseline_ms": base_ms,
            "candidates": cand, "candidate_errors": cand_err,
            "offline_best": off_name, "offline_best_ms": off_ms,
            "gap_vs_native": round(gap, 4) if gap is not None else None,
        })
        print(qid, "native", native, "base", base_name, base_ms,
              "offline", off_name, off_ms, "gap", gap, flush=True)

    # 方向信号：3 条查询 × 2 类扰动 × 2 批 × 5 对
    pert_defs = {
        "device_flip": ([], ["SET pg_strom.force_device = 'cpu'"]),
        "fusion_toggle": ([], ["SET pg_strom.enable_fusion = off"]),
    }
    dir_queries = ["T01", "T02", "ds_q77"]
    batch_deltas = {1: [], 2: []}
    dir_rows = []
    rng = random.Random(20261116)

    for qid in dir_queries:
        q = qmap[qid]
        for pname, (pa, pb) in pert_defs.items():
            deltas = []
            for batch in (1, 2):
                diffs = []
                for _ in range(5):
                    if rng.random() < 0.5:
                        ra = run(env, q, pa); rb = run(env, q, pb)
                    else:
                        rb = run(env, q, pb); ra = run(env, q, pa)
                    if ra.get("ms") is None or rb.get("ms") is None:
                        continue
                    diffs.append(rb["ms"] - ra["ms"])
                deltas.append(statistics.median(diffs))
                batch_deltas[batch].append(statistics.median(diffs))
            dir_rows.append({"query": qid, "perturbation": pname,
                             "delta_batch1": round(deltas[0], 3),
                             "delta_batch2": round(deltas[1], 3)})
            print("dir", qid, pname, deltas, flush=True)

    cos = cosine(batch_deltas[1], batch_deltas[2])
    undecidable = sum(
        1 for a, b in zip(batch_deltas[1], batch_deltas[2])
        if abs(a) < 1.0 or abs(b) < 1.0
    ) / max(len(batch_deltas[1]), 1)

    tiers = {}
    for tier in ("structure", "transfer", "memory"):
        gaps = [r["gap_vs_native"] for r in rows if r["tier"] == tier and r["gap_vs_native"] is not None]
        tiers[tier] = {"n": len(gaps),
                       "median_gap": round(statistics.median(gaps), 4) if gaps else None}

    payload = {
        "tuned_config": best_name,
        "queries": rows,
        "tiers": tiers,
        "direction": {
            "queries": dir_queries,
            "pairs_per_batch": 5,
            "cosine_between_batches": round(cos, 4),
            "undecidable_ratio": round(undecidable, 4),
            "rows": dir_rows,
        },
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("tiers", tiers)
    print("direction cosine", cos, "undecidable", undecidable)
    print("written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
