#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 10 补充：四组训练版本的统一对照。

四组：Q-Error、成本值型损失、朴素反传决策、方向保真。
前三组各训自己的骨干（线性基数估计器），方向组额外用方向损失微调；
朴素反传决策不训骨干，直接取既有预测增量的符号。
评估按查询留一交叉：训练用其余查询的配对标签，评估留在留出查询上。
结果：results/stage10/four_systems.json
"""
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
    for pos, rel in enumerate(order):
        dev_gpu = 1.0 if mask[rel] else 0.0
        gpu = scan_ms("gpu", float(rows[graph.relations[rel]]))
        if cache:
            gpu *= CACHE_FACTOR
        cpu = scan_ms("cpu", float(rows[graph.relations[rel]]))
        total += dev_gpu * gpu + (1 - dev_gpu) * cpu
        if pos == 0:
            continue
        rec = {"join_type": "Hash Join", "left_card": cur,
               "right_card": float(rows[graph.relations[rel]]), "equality": 1,
               "left_width": widths[graph.relations[order[pos - 1]]],
               "right_width": widths[graph.relations[rel]]}
        build = max(1.0, cur) * 32.0
        jg = join_ms(build)
        total += dev_gpu * jg + (1 - dev_gpu) * CPU_JOIN_FACTOR * jg
        cur = pred_rows(w, rec)
    return total


def pair_delta(w, p):
    cb = plan_cost(w, p["graph"], p["base"]["order"], p["base"]["mask"],
                   p["base"]["cache"], p["rows"], p["widths"])
    cv = plan_cost(w, p["graph"], p["var"]["order"], p["var"]["mask"],
                   p["var"]["cache"], p["rows"], p["widths"])
    return (cv - cb) / max(1.0, cb)


def main() -> int:
    t0 = time.monotonic()
    env = load_env(ROOT / "configs" / "server.yaml")
    recs = [json.loads(line) for line in
            (ROOT / "results/stage8/cardinality.jsonl").read_text().splitlines() if line]
    X = np.stack([estimator.featurize(r) for r in recs])
    y = np.log1p(np.array([max(0.0, r["out_card"]) for r in recs]))
    w_q, *_ = np.linalg.lstsq(X, y, rcond=None)
    wts = np.array([max(1.0, r["left_card"] * r["right_card"] ** 0.5) for r in recs])
    w_cv, *_ = np.linalg.lstsq(X * wts[:, None], y * wts, rcond=None)

    labels = json.loads((ROOT / "results/exp5_direction/direction_labels_v2.json").read_text())
    pairs = []
    for case in labels["cases"]:
        q = case["query"]
        tables = TABLES[q]
        graph = QueryGraph(tables, {(i, i + 1): "k" for i in range(len(tables) - 1)})
        rows = {t: int(run_psql(env, "tpch", [f"SELECT count(*) FROM {t}"]).out.strip())
                for t in tables}
        widths = {t: int(run_psql(env, "tpch",
                   ["SELECT coalesce(max(avg_width), 16) FROM pg_stats "
                    f"WHERE tablename = '{t}'"]).out.strip() or 16) for t in tables}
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
                          "base": base, "var": v, "rel": p["relative"],
                          "undecidable": p["undecidable"],
                          "base_ms": case["base_ms"],
                          "predicted_delta": p["predicted_delta"]})

    def decision_loss(w, training):
        loss = 0.01 * float(np.sum(w ** 2))
        for p in training:
            if p["undecidable"]:
                continue
            sign = 1.0 if p["rel"] > 0 else -1.0
            z = sign * pair_delta(w, p) / 0.05
            loss += math.log1p(math.exp(-z))
        return loss

    def direction_loss(w, training, lam=0.1):
        loss = float(np.mean((X @ w - y) ** 2)) + 0.01 * float(np.sum(w ** 2))
        for p in training:
            if p["undecidable"]:
                continue
            sign = 1.0 if p["rel"] > 0 else -1.0
            z = sign * pair_delta(w, p) / 0.05
            loss += lam * math.log1p(math.exp(-z))
        return loss

    def train_weights(w0, records, loss_fn):
        w = w0.copy()
        for _ in range(200):
            grad = np.zeros_like(w)
            for i in range(len(w)):
                up, dn = w.copy(), w.copy()
                up[i] += eps
                dn[i] -= eps
                grad[i] = (loss_fn(up, records) - loss_fn(dn, records)) / (2 * eps)
            w = np.clip(w - 0.05 * grad, -5.0, 5.0)
        return w

    eps = 1e-4
    metrics = {name: {"sign_ok": 0, "sign_n": 0, "same_ok": 0, "same_n": 0,
                      "value_err": []}
               for name in ("qerror", "cost_value", "naive", "direction")}
    folds = []
    for held in sorted({p["q"] for p in pairs}):
        train = [p for p in pairs if p["q"] != held]
        test = [p for p in pairs if p["q"] == held]
        w_naive = train_weights(w_q, train, decision_loss)
        w_dir = train_weights(w_q, train, direction_loss)
        weights = {"qerror": w_q, "cost_value": w_cv,
                   "naive": w_naive, "direction": w_dir}
        for p in test:
            actual = ("same" if p["undecidable"] else
                      ("better" if p["rel"] < 0 else "worse"))
            for name, w in weights.items():
                val = pair_delta(w, p)
                pred = ("same" if abs(val) < 0.03 else
                        ("better" if val < 0 else "worse"))
                m = metrics[name]
                if actual == "same":
                    m["same_n"] += 1
                    m["same_ok"] += int(pred == "same")
                else:
                    m["sign_n"] += 1
                    m["sign_ok"] += int(pred == actual)
                    m["value_err"].append(abs(float(val) - p["rel"]))
        folds.append({"held_query": held, "train_pairs": len(train),
                      "test_pairs": len(test)})

    out = {"protocol": {"folds": folds, "collection": {
        "pairs": len(pairs), "executions_per_pair": 4,
        "total_executions": len(pairs) * 4}},
        "variants": {}}
    for name, m in metrics.items():
        out["variants"][name] = {
            "sign_accuracy": round(m["sign_ok"] / max(1, m["sign_n"]), 3),
            "sign_n": m["sign_n"],
            "same_accuracy": round(m["same_ok"] / max(1, m["same_n"]), 3),
            "same_n": m["same_n"],
            "value_mae": (round(float(np.mean(m["value_err"])), 3)
                          if m["value_err"] else None)}
    out["training_ms"] = round((time.monotonic() - t0) * 1000, 1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (ROOT / "results/exp5_direction/four_systems.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
