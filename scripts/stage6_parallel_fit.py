#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：并行加速比饱和模型拟合。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "exp2_cost_model" / "parallel.json"


def fit(points):
    best = None
    for a in np.linspace(0.0, 8.0, 81):
        for b in np.linspace(0.02, 2.0, 100):
            err = 0.0
            for w, s in points:
                pred = 1.0 + a * (1.0 - math.exp(-b * w))
                err += (pred - s) ** 2
            err /= len(points)
            if best is None or err < best[0]:
                best = (err, float(a), float(b))
    return {"asymptote": round(best[1], 3), "rate": round(best[2], 3),
            "mse": round(best[0], 6)}


def main() -> int:
    data = json.loads(SRC.read_text())
    out = {"tables": {}}
    for table, modes in data["tables"].items():
        out["tables"][table] = {}
        for mode, rows in modes.items():
            points = [(rows[str(w)]["workers"], rows[str(w)]["speedup"])
                      for w in (1, 2, 4, 8) if rows.get(str(w), {}).get("speedup")]
            if points:
                out["tables"][table][mode] = fit(points)
    p = ROOT / "results" / "exp2_cost_model" / "parallel_fit.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
