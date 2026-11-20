#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：并发循环求解与回退规则。"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "results" / "stage5" / "labels_full_v3.jsonl"
MODEL = ROOT / "results" / "exp2_cost_model" / "concurrency_model.json"

QUERIES = ["tpch_q5", "tpch_q9", "tpch_q10", "tpch_q16"]
GPU_CONFIGS = {"native", "gpu", "order_fwd", "order_rev", "order_rot", "fusion_off"}
CPU_CONFIGS = {"cpu", "par_off", "gpucache_off", "scan_cpu"}
MAX_ITER = 10
DEFAULT_C = 0.12


def main() -> int:
    rows = [json.loads(l) for l in LABELS.read_text().splitlines() if l.strip()]
    model = json.loads(MODEL.read_text())
    factors = model.get("interference_factors", {})

    medians = {}
    for q in QUERIES:
        medians[q] = {}
        for cfg in GPU_CONFIGS | CPU_CONFIGS:
            vals = [r["exec_ms"] for r in rows
                    if r["query"] == q and r["config"] == cfg and r["status"] == "ok"]
            if vals:
                medians[q][cfg] = statistics.median(vals)

    c_of = {"tpch_q10": 0.61, "tpch_q9": 0.12}
    history = []
    assignment = {q: min(medians[q], key=medians[q].get) for q in QUERIES if medians[q]}
    converged = False
    fallback = False

    for iteration in range(1, MAX_ITER + 1):
        n_gpu = sum(1 for q, cfg in assignment.items() if cfg in GPU_CONFIGS)
        new_assignment = {}
        for q in QUERIES:
            if q not in medians:
                continue
            c = c_of.get(q, DEFAULT_C)
            factor = 1.0 + c * (n_gpu - 1)
            scored = {cfg: (ms * factor if cfg in GPU_CONFIGS else ms)
                      for cfg, ms in medians[q].items()}
            new_assignment[q] = min(scored, key=scored.get)
        key = tuple(sorted(new_assignment.items()))
        if key == tuple(sorted(assignment.items())):
            converged = True
            assignment = new_assignment
            break
        if key in history:
            fallback = True
            break
        history.append(key)
        assignment = new_assignment
    else:
        fallback = True

    n_gpu = sum(1 for q, cfg in assignment.items() if cfg in GPU_CONFIGS)
    details = {}
    for q in QUERIES:
        if q not in medians:
            continue
        cfg = assignment[q]
        c = c_of.get(q, DEFAULT_C)
        factor = 1.0 + c * (n_gpu - 1)
        details[q] = {"config": cfg, "isolated_ms": round(medians[q][cfg], 1),
                      "adjusted_ms": round(medians[q][cfg] * (factor if cfg in GPU_CONFIGS else 1.0), 1)}
    out = {"iterations": iteration, "converged": converged, "fallback": fallback,
           "gpu_queries": n_gpu, "max_iter": MAX_ITER,
           "assignment": assignment, "details": details,
           "estimated_wall_ms": max(d["adjusted_ms"] for d in details.values()) if details else None}
    p = ROOT / "results" / "exp2_cost_model" / "solver.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
