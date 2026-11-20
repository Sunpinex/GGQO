#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：GPU 扫描规模律与留一验证。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def fit_power(rows, times):
    best = None
    for c in np.linspace(0.4, 1.0, 121):
        X = np.vstack([np.ones_like(rows), rows ** c]).T
        coef, *_ = np.linalg.lstsq(X, times, rcond=None)
        pred = X @ coef
        err = float(np.mean((pred - times) ** 2))
        if best is None or err < best[0]:
            best = (err, float(coef[0]), float(coef[1]), float(c))
    return best


def main() -> int:
    micro = json.loads((ROOT / "results/exp2_cost_model/microbench.json").read_text())
    points = [(v["rows"], v["gpu"]["ms"]) for v in micro["tables"].values()
              if v["gpu"].get("ms") and all(n > 0 for n in v["gpu"].get("gpu_nodes", []))]
    rows = np.array([p[0] for p in points], dtype=float)
    times = np.array([p[1] for p in points], dtype=float)

    _, a, b, c = fit_power(rows, times)
    pred = a + b * rows ** c
    power = {"a": round(a, 3), "b": round(b, 6), "c": round(c, 4),
             "rmse": round(float(np.sqrt(np.mean((pred - times) ** 2))), 3)}

    lin = np.polyfit(rows, times, 1)
    pred_lin = np.polyval(lin, rows)
    linear = {"startup": round(float(lin[1]), 3), "ms_per_mrow": round(float(lin[0]) * 1e6, 3),
              "rmse": round(float(np.sqrt(np.mean((pred_lin - times) ** 2))), 3)}

    loo = {"power": [], "linear": []}
    for i in range(len(rows)):
        mask = np.arange(len(rows)) != i
        _, a_i, b_i, c_i = fit_power(rows[mask], times[mask])
        p_i = a_i + b_i * rows[i] ** c_i
        loo["power"].append(round(abs(p_i - times[i]) / times[i], 4))
        lin_i = np.polyfit(rows[mask], times[mask], 1)
        p_l = np.polyval(lin_i, rows[i])
        loo["linear"].append(round(abs(p_l - times[i]) / times[i], 4))

    out = {"points": [{"rows": int(r), "ms": float(t)} for r, t in points],
           "power": power, "linear": linear,
           "loo": {"power": loo["power"], "linear": loo["linear"],
                   "power_median": round(float(np.median(loo["power"])), 4),
                   "linear_median": round(float(np.median(loo["linear"])), 4)}}
    p = ROOT / "results" / "exp2_cost_model" / "scaling.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
