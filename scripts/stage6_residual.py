#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：残差、数值稳定性与可微性检查。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo import costmodel as cm  # noqa: E402


def main() -> int:
    micro = json.loads((ROOT / "results/exp2_cost_model/microbench.json").read_text())
    transfer = json.loads((ROOT / "results/exp2_cost_model/transfer.json").read_text())
    out = {"scan": {}, "join": {}, "checks": {}}

    scan_rows = [(v["rows"], v["gpu"]["ms"]) for v in micro["tables"].values()
                 if v["gpu"].get("ms") and all(n > 0 for n in v["gpu"].get("gpu_nodes", []))]
    pred = np.array([cm.scan_ms("gpu", r) for r, _ in scan_rows])
    meas = np.array([m for _, m in scan_rows])
    rel = np.abs(pred - meas) / meas
    out["scan"] = {"n": len(scan_rows),
                   "mae_ms": round(float(np.mean(np.abs(pred - meas))), 3),
                   "median_rel_error": round(float(np.median(rel)), 4),
                   "max_rel_error": round(float(np.max(rel)), 4)}

    join_rows = [(v["gpu"]["bytes"], v["gpu"]["ms"]) for v in transfer["cases"].values()
                 if v["gpu"].get("ms") and v["gpu"].get("bytes")]
    pred_j = np.array([cm.join_ms(b) for b, _ in join_rows])
    meas_j = np.array([m for _, m in join_rows])
    rel_j = np.abs(pred_j - meas_j) / meas_j
    out["join"] = {"n": len(join_rows),
                   "mae_ms": round(float(np.mean(np.abs(pred_j - meas_j))), 3),
                   "median_rel_error": round(float(np.median(rel_j)), 4),
                   "max_rel_error": round(float(np.max(rel_j)), 4)}

    x = np.vstack([np.ones_like(pred), pred]).T
    coef, *_ = np.linalg.lstsq(x, meas, rcond=None)
    corrected = x @ coef
    out["residual_scan"] = {"a": round(float(coef[0]), 3), "b": round(float(coef[1]), 4),
                            "median_rel_error": round(float(np.median(np.abs(corrected - meas) / meas)), 4)}

    edges = [cm.scan_ms("gpu", r) for r in (0, 1, 1e6, 1e9)]
    out["checks"]["edge_finite"] = all(bool(np.isfinite(e)) and e > 0 for e in edges)
    out["checks"]["edge_values"] = [round(e, 3) for e in edges]

    h = 1.0
    d_rows = (cm.scan_ms("gpu", 1e6 + h) - cm.scan_ms("gpu", 1e6)) / h
    d_bytes = (cm.join_ms(1e6 + h) - cm.join_ms(1e6)) / h
    out["checks"]["derivative_rows"] = round(float(d_rows), 6)
    out["checks"]["derivative_bytes"] = round(float(d_bytes), 6)
    out["checks"]["derivatives_finite"] = bool(np.isfinite(d_rows) and np.isfinite(d_bytes))

    lo, hi = 0.0, 1e7
    for _ in range(60):
        mid = (lo + hi) / 2
        if cm.scan_ms("gpu", mid) < cm.scan_ms("cpu", mid):
            hi = mid
        else:
            lo = mid
    out["checks"]["break_even_rows"] = int(hi)
    out["checks"]["break_even_continuity"] = abs(cm.scan_ms("gpu", hi) - cm.scan_ms("cpu", hi)) < 0.01

    p = ROOT / "results" / "exp2_cost_model" / "residual.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
