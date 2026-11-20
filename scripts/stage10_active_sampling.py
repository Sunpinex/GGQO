#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 10：主动采样负面对照（模拟采集，不新增执行）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

BLOCKS = ["device_last_cpu", "order_reversed", "order_swap_0_1",
          "cache_off", "pinned_2mb", "fusion_on", "build_swap"]


def vec(p, base):
    pred_rel = p["predicted_delta"] / max(1.0, base)
    out = [pred_rel, abs(pred_rel), np.log1p(base)]
    out += [1.0 if p["block"] == b else 0.0 for b in BLOCKS]
    return np.array(out)


def fit(X, y3):
    W = np.zeros((X.shape[1], 3))
    counts = np.bincount(y3, minlength=3).astype(float)
    cw = len(y3) / (3.0 * np.maximum(counts, 1.0))
    sw = cw[y3]
    for _ in range(600):
        z = X @ W
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        grad = (X * sw[:, None]).T @ (p - np.eye(3)[y3]) / len(y3) + 0.1 * W
        W -= 0.1 * grad
    return W


def predict(W, X):
    z = X @ W
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def main() -> int:
    data = json.loads((ROOT / "results/exp5_direction/direction_labels_v2.json").read_text())
    rows = []
    for case in data["cases"]:
        base = case["base_ms"]
        for p in case["pairs"]:
            if "error" in p:
                continue
            rel = p["relative"]
            y3 = 1 if p["undecidable"] else (0 if rel < 0 else 2)
            rows.append({"q": case["query"], "x": vec(p, base), "y3": y3,
                         "undecidable": p["undecidable"]})
    rng = np.random.default_rng(7)
    out = {"seed": 4, "batches": 3, "batch": 4, "folds": []}
    for held in sorted({r["q"] for r in rows}):
        pool = [r for r in rows if r["q"] != held]
        test = [r for r in rows if r["q"] == held]
        Xte = np.stack([r["x"] for r in test])
        idx = np.arange(len(pool))

        def evaluate(sel):
            Xtr = np.stack([pool[i]["x"] for i in sel])
            ytr = np.array([pool[i]["y3"] for i in sel])
            W = fit(Xtr, ytr)
            pred = np.argmax(predict(W, Xte), axis=1)
            sign_ok = sign_n = same_ok = same_n = 0
            for i, r in enumerate(test):
                if r["undecidable"]:
                    same_n += 1
                    same_ok += int(pred[i] == 1)
                else:
                    sign_n += 1
                    actual = 0 if pool[i]["y3"] != 0 else 0
                    need = 1 if r["y3"] == 1 else r["y3"]
                    sign_ok += int(pred[i] == r["y3"])
            return sign_ok, sign_n, same_ok, same_n

        seed = list(rng.choice(idx, out["seed"], replace=False))
        active = list(seed)
        random_sel = list(seed)
        for _ in range(out["batches"]):
            Xtr = np.stack([pool[i]["x"] for i in active])
            ytr = np.array([pool[i]["y3"] for i in active])
            W = fit(Xtr, ytr)
            prob = predict(W, np.stack([r["x"] for r in pool]))
            ent = -np.sum(prob * np.log(prob + 1e-12), axis=1)
            cand = [i for i in idx if i not in active]
            pick = sorted(cand, key=lambda i: -ent[i])[:out["batch"]]
            active.extend(pick)
            rest = [i for i in idx if i not in random_sel]
            random_sel.extend(list(rng.choice(rest, out["batch"], replace=False)))
        a_s, a_sn, a_m, a_mn = evaluate(active)
        r_s, r_sn, r_m, r_mn = evaluate(random_sel)
        out["folds"].append({
            "held": held,
            "active": {"sign": round(a_s / max(1, a_sn), 3), "same": round(a_m / max(1, a_mn), 3)},
            "random": {"sign": round(r_s / max(1, r_sn), 3), "same": round(r_m / max(1, r_mn), 3)},
        })
        print(json.dumps(out["folds"][-1], ensure_ascii=False), flush=True)
    out["summary"] = {
        "active_sign": round(float(np.mean([f["active"]["sign"] for f in out["folds"]])), 3),
        "random_sign": round(float(np.mean([f["random"]["sign"] for f in out["folds"]])), 3),
        "active_same": round(float(np.mean([f["active"]["same"] for f in out["folds"]])), 3),
        "random_same": round(float(np.mean([f["random"]["same"] for f in out["folds"]])), 3),
    }
    print(json.dumps(out["summary"], ensure_ascii=False))
    (ROOT / "results/exp5_direction/active_sampling.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
