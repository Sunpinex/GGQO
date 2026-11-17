# -*- coding: utf-8 -*-
"""阶段 8：基础可微基数估计器。

线性模型：log(输出基数) = w · φ(输入)，φ 为对数基数、连接类型与宽度特征。
梯度解析可写，训练用最小二乘闭式解。
"""
from __future__ import annotations

import json
import math

import numpy as np

FEATURES = ["bias", "log_left", "log_right", "equality",
            "hash", "merge", "nestloop", "log_left_width", "log_right_width"]


def featurize(rec: dict) -> np.ndarray:
    return np.array([
        1.0,
        math.log1p(max(0.0, rec["left_card"])),
        math.log1p(max(0.0, rec["right_card"])),
        float(rec.get("equality", 0)),
        1.0 if "Hash" in rec.get("join_type", "") else 0.0,
        1.0 if "Merge" in rec.get("join_type", "") else 0.0,
        1.0 if rec.get("join_type") == "Nested Loop" else 0.0,
        math.log1p(max(0, rec.get("left_width", 0))),
        math.log1p(max(0, rec.get("right_width", 0))),
    ], dtype=float)


def fit(records: list[dict]) -> dict:
    X = np.stack([featurize(r) for r in records])
    y = np.log1p(np.array([max(0.0, r["out_card"]) for r in records]))
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    return {"features": FEATURES, "weights": [float(v) for v in w]}


def predict_log(params: dict, rec: dict) -> float:
    w = np.array(params["weights"])
    return float(w @ featurize(rec))


def predict_rows(params: dict, rec: dict) -> float:
    return math.expm1(predict_log(params, rec))


def loss_grad(params: dict, records: list[dict]) -> tuple[float, np.ndarray]:
    X = np.stack([featurize(r) for r in records])
    y = np.log1p(np.array([max(0.0, r["out_card"]) for r in records]))
    w = np.array(params["weights"])
    resid = X @ w - y
    loss = float(0.5 * np.mean(resid ** 2))
    grad = X.T @ resid / len(records)
    return loss, grad


def save(path: str, params: dict, extra: dict | None = None) -> None:
    payload = dict(params)
    if extra:
        payload.update(extra)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
