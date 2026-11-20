#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 10：估计器骨干重训（Q-Error、成本加权、方向正则）。"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo import estimator  # noqa: E402
from ggqo.config import load_env  # noqa: E402
from ggqo.costmodel import PARALLEL, join_ms, scan_ms  # noqa: E402
from ggqo.db import run_psql  # noqa: E402
from ggqo.representation import QueryGraph  # noqa: E402

CPU_JOIN_FACTOR = 2.38
CACHE_FACTOR = 0.298
TABLES = {
    3: ["customer", "orders", "lineitem"],
    12: ["lineitem", "orders"],
    14: ["lineitem", "part"],
    19: ["part", "lineitem"],
}


def pred_rows(w, rec):
    z = float(np.clip(np.dot(w, estimator.featurize(rec)), -20.0, 20.0))
    return max(1.0, math.expm1(z))


def plan_cost(w, graph, order, mask, cache, rows, widths):
    total = 0.0
    cur = float(rows[graph.relations[order[0]]])
    cache_on = bool(cache)
    for pos, rel in enumerate(order):
        dev_gpu = 1.0 if mask[rel] else 0.0
        gpu = scan_ms("gpu", float(rows[graph.relations[rel]]))
        if cache_on:
            gpu *= CACHE_FACTOR
        cpu = scan_ms("cpu", float(rows[graph.relations[rel]]))
        total += dev_gpu * gpu + (1 - dev_gpu) * cpu
        if pos == 0:
            continue
        rec = {"join_type": "Hash Join", "left_card": cur,
               "right_card": float(rows[graph.relations[rel]]), "equality": 1,
               "left_width": widths[graph.relations[order[pos - 1]]],
               "right_width": widths[graph.relations[rel]]}
        build = float(rows[graph.relations[rel]]) * float(widths[graph.relations[rel]])
        jg = join_ms(build)
        total += dev_gpu * jg + (1 - dev_gpu) * CPU_JOIN_FACTOR * jg
        cur = pred_rows(w, rec)
    par = 1.0 + PARALLEL["A"] * (1 - math.exp(-PARALLEL["b"] * 0))
    return total / par


def main() -> int:
    t0 = time.monotonic()
    env = load_env(ROOT / "configs" / "server.yaml")
    recs = [json.loads(line) for line in
            (ROOT / "results/stage8/cardinality.jsonl").read_text().splitlines() if line]
    X = np.stack([estimator.featurize(r) for r in recs])
    y = np.log1p(np.array([max(0.0, r["out_card"]) for r in recs]))
    w_q, *_ = np.linalg.lstsq(X, y, rcond=None)
    wts = np.array([max(1.0, r["left_card"] * r["right_card"] ** 0.5) for r in recs])
    Xw = X * wts[:, None]
    w_cv, *_ = np.linalg.lstsq(Xw, y * wts, rcond=None)

    labels = json.loads((ROOT / "results/exp5_direction/direction_labels_v2.json").read_text())
    pairs = []
    for case in labels["cases"]:
        q = case["query"]
        tables = TABLES[q]
        graph = QueryGraph(tables, {(i, i + 1): "k" for i in range(len(tables) - 1)})
        rows = {t: int(run_psql(env, "tpch", [f"SELECT count(*) FROM {t}"]).out.strip())
                for t in tables}
        widths = {}
        for t in tables:
            widths[t] = int(run_psql(env, "tpch",
                ["SELECT coalesce(max(avg_width), 16) FROM pg_stats "
                 f"WHERE tablename = '{t}'"]).out.strip() or 16)
        order = list(range(len(tables)))
        base = {"mask": [True] * len(tables), "order": order, "cache": True}
        for p in case["pairs"]:
            if p["block"] not in ("device_last_cpu", "order_reversed",
                                  "order_swap_0_1", "cache_off"):
                continue
            v = dict(base)
            if p["block"] == "device_last_cpu":
                v["mask"] = base["mask"][:-1] + [False]
            elif p["block"] == "order_reversed":
                v["order"] = list(reversed(order))
            elif p["block"] == "order_swap_0_1":
                v["order"] = [1, 0] + order[2:]
            else:
                v["cache"] = False
            pairs.append({"q": q, "graph": graph, "rows": rows, "widths": widths,
                          "base": base, "var": v,
                          "rel": p["relative"], "undecidable": p["undecidable"]})

    def pair_delta(w, p):
        cb = plan_cost(w, p["graph"], p["base"]["order"], p["base"]["mask"],
                       p["base"]["cache"], p["rows"], p["widths"])
        cv = plan_cost(w, p["graph"], p["var"]["order"], p["var"]["mask"],
                       p["var"]["cache"], p["rows"], p["widths"])
        return (cv - cb) / max(1.0, cb)

    def value_loss(w):
        return float(np.mean((X @ w - y) ** 2))

    def direction_loss(w, lam=0.1):
        loss = value_loss(w) + 0.01 * float(np.sum(w ** 2))
        for p in pairs:
            if p["undecidable"]:
                continue
            sign = 1.0 if p["rel"] > 0 else -1.0
            z = sign * pair_delta(w, p) / 0.05
            loss += lam * math.log1p(math.exp(-z))
        return loss

    eps = 1e-4
    w_dir = w_q.copy()
    for _ in range(200):
        grad = np.zeros_like(w_dir)
        for i in range(len(w_dir)):
            up, dn = w_dir.copy(), w_dir.copy()
            up[i] += eps
            dn[i] -= eps
            grad[i] = (direction_loss(up) - direction_loss(dn)) / (2 * eps)
        w_dir -= 0.05 * grad
        w_dir = np.clip(w_dir, -5.0, 5.0)

    out = {"weights": {"qerror": [round(float(v), 4) for v in w_q],
                       "cost_value": [round(float(v), 4) for v in w_cv],
                       "direction": [round(float(v), 4) for v in w_dir]},
           "value_mse": {"qerror": round(value_loss(w_q), 4),
                         "cost_value": round(value_loss(w_cv), 4),
                         "direction": round(value_loss(w_dir), 4)},
           "direction": {}}
    for name, w in (("qerror", w_q), ("cost_value", w_cv), ("direction", w_dir)):
        sign_ok = sign_n = same_ok = same_n = 0
        for p in pairs:
            pred = pair_delta(w, p)
            same = abs(pred) < 0.03
            actual_same = p["undecidable"]
            if actual_same:
                same_n += 1
                same_ok += int(same)
            else:
                sign_n += 1
                sign_ok += int((pred > 0) == (p["rel"] > 0))
        out["direction"][name] = {
            "sign_accuracy": round(sign_ok / max(1, sign_n), 3), "sign_n": sign_n,
            "same_accuracy": round(same_ok / max(1, same_n), 3), "same_n": same_n}
    out["training_ms"] = round((time.monotonic() - t0) * 1000, 1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (ROOT / "results/exp5_direction/backbone.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
