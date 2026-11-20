#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：留出验证（拟合与验证分离）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.costmodel import scan_ms  # noqa: E402


def main() -> int:
    micro = json.loads((ROOT / "results/exp2_cost_model/microbench.json").read_text())
    transfer = json.loads((ROOT / "results/exp2_cost_model/transfer.json").read_text())
    out = {}

    scan = {t: (v["rows"], v["gpu"]["ms"]) for t, v in micro["tables"].items()
            if v["gpu"].get("ms") and all(n > 0 for n in v["gpu"].get("gpu_nodes", []))}
    fit_tables = ["supplier", "customer", "partsupp"]
    x = np.array([scan[t][0] for t in fit_tables], dtype=float)
    y = np.array([scan[t][1] for t in fit_tables], dtype=float)

    def _fit_power(xv, yv):
        best = None
        for c in np.linspace(0.35, 0.95, 121):
            X = np.column_stack([np.ones_like(xv), np.power(xv, c)])
            coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
            sse = float(((X @ coef - yv) ** 2).sum())
            if best is None or sse < best[0]:
                best = (sse, float(coef[0]), float(coef[1]), float(c))
        return best[1], best[2], best[3]

    a_fit, b_fit, c_fit = _fit_power(x, y)
    preds = {}
    for t in ("orders", "lineitem"):
        rows, ms = scan[t]
        predicted = a_fit + b_fit * rows ** c_fit
        preds[t] = {"measured": round(ms, 1), "predicted": round(predicted, 1),
                    "rel_error": round(abs(predicted - ms) / ms, 4)}
    out["scan"] = {"fit_tables": fit_tables, "holdout": preds,
                   "fit_params": [round(a_fit, 6), round(b_fit, 6), round(c_fit, 6)],
                   "form": "a + b * rows^c"}

    cases = [(v["gpu"]["bytes"], v["gpu"]["ms"]) for v in transfer["cases"].values()
             if v["gpu"].get("ms") and v["gpu"].get("bytes")]
    fit_cases, holdout_case = cases[:3], cases[3]
    xb = np.array([c[0] for c in fit_cases], dtype=float) / (1024 * 1024)
    yb = np.array([c[1] for c in fit_cases], dtype=float)
    slope_b, intercept_b = np.polyfit(xb, yb, 1)
    predicted = intercept_b + slope_b * (holdout_case[0] / (1024 * 1024))
    out["join"] = {"holdout_bytes": holdout_case[0],
                   "measured": round(holdout_case[1], 1),
                   "predicted": round(float(predicted), 1),
                   "rel_error": round(abs(predicted - holdout_case[1]) / holdout_case[1], 4),
                   "startup_ms": round(float(intercept_b), 3),
                   "ms_per_mib": round(float(slope_b), 3)}

    direction = []
    for t, v in micro["tables"].items():
        cpu, gpu = v["cpu"].get("ms"), v["gpu"].get("ms")
        if cpu and gpu:
            rows = v["rows"]
            pred_gpu = scan_ms("gpu", rows) < scan_ms("cpu", rows)
            direction.append({"table": t, "rows": rows, "cpu": cpu, "gpu": gpu,
                              "gpu_faster": gpu < cpu,
                              "predicted_gpu_faster": pred_gpu,
                              "correct": pred_gpu == (gpu < cpu)})
    out["direction"] = {"cases": direction,
                        "accuracy": round(sum(1 for d in direction if d["correct"]) / len(direction), 3)}

    p = ROOT / "results" / "exp2_cost_model" / "holdout.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
