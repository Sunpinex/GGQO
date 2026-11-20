#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 10：四组训练版本对照（决策层，估计器固定）。"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

BLOCKS = ["device_last_cpu", "order_reversed", "order_swap_0_1",
          "cache_off", "pinned_2mb", "fusion_on", "build_swap"]


def features(p, base_ms, pred_base):
    pred_rel = p["predicted_delta"] / max(1.0, pred_base)
    vec = [pred_rel, abs(pred_rel), np.log1p(base_ms)]
    vec += [1.0 if p["block"] == b else 0.0 for b in BLOCKS]
    return np.array(vec, dtype=float)


def fit_ridge(X, y, lam=1.0, w=None):
    if w is None:
        w = np.ones(len(y))
    Xw = X * w[:, None]
    A = Xw.T @ X + lam * np.eye(X.shape[1])
    b = Xw.T @ y
    return np.linalg.solve(A, b)


def fit_logistic(X, y3, lam=1.0, sw=None):
    W = np.zeros((X.shape[1], 3))
    counts = np.bincount(y3, minlength=3).astype(float)
    cw = len(y3) / (3.0 * np.maximum(counts, 1.0))
    row = cw[y3] if sw is None else cw[y3] * sw
    for _ in range(800):
        z = X @ W
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        Y = np.eye(3)[y3]
        grad = (X * row[:, None]).T @ (p - Y) / len(y3) + lam * W
        W -= 0.1 * grad
    return W


def main() -> int:
    data = json.loads((ROOT / "results/exp5_direction/direction_labels_v2.json").read_text())
    rows = []
    for case in data["cases"]:
        base = case["base_ms"]
        for p in case["pairs"]:
            if "error" in p:
                continue
            # 基准预测代价由预测增量与已知结构近似：pred_base = variant - delta
            pred_base = max(1.0, p["predicted_delta"] / max(1e-6, p["relative"]) if p["relative"] else 1.0)
            rel = p["relative"]
            if p["undecidable"]:
                y3 = 1
            elif rel < 0:
                y3 = 0
            else:
                y3 = 2
            rows.append({"query": case["query"], "block": p["block"],
                         "x": features(p, base, pred_base), "rel": rel,
                         "y3": y3, "undecidable": p["undecidable"],
                         "pred_rel": p["predicted_delta"] / max(1.0, pred_base),
                         "base_ms": base})
    out = {"n": len(rows), "variants": {}}
    t0 = time.monotonic()
    queries = sorted({r["query"] for r in rows})
    metrics = {name: {"sign_ok": 0, "sign_n": 0, "same_ok": 0, "same_n": 0,
                      "value_err": []}
               for name in ("qerror", "cost_value", "naive", "direction")}
    for held in queries:
        train = [r for r in rows if r["query"] != held]
        test = [r for r in rows if r["query"] == held]
        Xtr = np.stack([r["x"] for r in train])
        Xte = np.stack([r["x"] for r in test])
        yval = np.clip(np.array([r["rel"] for r in train]), -5.0, 5.0)
        y3 = np.array([r["y3"] for r in train])
        base_w = np.array([0.5 if r["undecidable"] else 1.0 for r in train])
        weights = base_w * (np.array([abs(r["pred_rel"]) + 0.05 for r in train]))
        w_q = fit_ridge(Xtr, yval, w=base_w)
        w_c = fit_ridge(Xtr, yval, w=weights)
        W_d = fit_logistic(Xtr, y3, sw=base_w)
        preds = {
            "qerror": Xte @ w_q,
            "cost_value": Xte @ w_c,
            "naive": np.array([r["pred_rel"] for r in test]),
            "direction": np.argmax(Xte @ W_d, axis=1),
        }
        for i, r in enumerate(test):
            actual = "same" if r["undecidable"] else ("better" if r["rel"] < 0 else "worse")
            for name in metrics:
                if name == "direction":
                    idx = int(preds[name][i])
                    pred = "better" if idx == 0 else "worse" if idx == 2 else "same"
                else:
                    val = float(preds[name][i])
                    pred = "better" if val < 0 else "worse" if val > 0 else "same"
                m = metrics[name]
                if actual == "same":
                    m["same_n"] += 1
                    m["same_ok"] += int(pred == "same")
                else:
                    m["sign_n"] += 1
                    m["sign_ok"] += int(pred == actual)
                    if name in ("qerror", "cost_value"):
                        m["value_err"].append(abs(float(preds[name][i]) - r["rel"]))
    for name, m in metrics.items():
        out["variants"][name] = {
            "sign_accuracy": round(m["sign_ok"] / max(1, m["sign_n"]), 3),
            "sign_n": m["sign_n"],
            "same_accuracy": round(m["same_ok"] / max(1, m["same_n"]), 3),
            "same_n": m["same_n"],
            "value_mae": round(float(np.mean(m["value_err"])), 3) if m["value_err"] else None,
        }
    out["training_ms"] = round((time.monotonic() - t0) * 1000, 1)
    out["collection"] = {"pairs": 25,
                         "executions_per_pair": 4,
                         "total_executions": 25 * 4,
                         "note": "含基准与扰动各四次执行"}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (ROOT / "results/exp5_direction/four_variants.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
