#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：结构排序特征筛选与复核。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

FEATURES = ["cost", "probe_rows", "max_inter", "sum_inter", "final_rows"]


def main() -> int:
    data = json.loads((ROOT / "results/stage9/structure_data.json").read_text())
    points = []
    for case in data["cases"]:
        for o in case["orders"]:
            if o["ms"] is not None:
                points.append({"query": case["query"], "order": o["order"], **o})
    out = {"n_points": len(points), "single_feature": [], "pairs": []}

    # 单特征：查询内排序是否与实测一致
    for f in FEATURES:
        match = 0
        total = 0
        for q in sorted({p["query"] for p in points}):
            sub = [p for p in points if p["query"] == q]
            if len(sub) >= 3:
                total += 1
                best_f = min(sub, key=lambda p: p[f])
                best_m = min(sub, key=lambda p: p["ms"])
                match += best_f is best_m
        out["single_feature"].append({"feature": f, "queries_matched": match,
                                      "queries": total})

    # 两两特征：中心化最小二乘的留一点误差
    for i in range(len(FEATURES)):
        for j in range(i + 1, len(FEATURES)):
            X, y, groups = [], [], []
            for p in points:
                X.append([p[FEATURES[i]], p[FEATURES[j]]])
                y.append(p["ms"])
                groups.append(p["query"])
            X = np.array(X, float)
            y = np.array(y, float)
            groups = np.array(groups)
            errs = []
            for k in range(len(y)):
                mask = np.arange(len(y)) != k
                Xc, yc = X[mask], y[mask]
                # 查询内中心化
                Xn, yn = [], []
                for q in set(groups[mask]):
                    sel = groups[mask] == q
                    if sel.sum() < 2:
                        continue
                    Xn.append(Xc[sel] - Xc[sel].mean(axis=0))
                    yn.append(yc[sel] - yc[sel].mean())
                if not Xn:
                    continue
                Xn = np.vstack(Xn)
                yn = np.concatenate(yn)
                coef, *_ = np.linalg.lstsq(Xn, yn, rcond=None)
                pred = float(np.dot(X[k], coef))
                errs.append(abs(pred - y[k]))
            out["pairs"].append({"features": [FEATURES[i], FEATURES[j]],
                                 "loo_mae_ms": round(float(np.mean(errs)), 1) if errs else None})
    out["pairs"].sort(key=lambda r: r["loo_mae_ms"] if r["loo_mae_ms"] is not None else 1e9)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (ROOT / "results/stage9/structure_refit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
