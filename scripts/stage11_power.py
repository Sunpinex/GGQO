#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：功效分析（Wilcoxon 符号秩，n=7）。"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def power_all_same(n, delta, sigma, sims=20000, rng=None):
    """近似：双侧 α=0.05 在 n=7 时要求全部差值同号。"""
    if rng is None:
        rng = np.random.default_rng(0)
    logs = np.log(1 - delta) + sigma * rng.standard_normal((sims, n))
    return float(np.mean(np.all(logs < 0, axis=1)))


def main() -> int:
    data = json.loads((ROOT / "results/stage11/main_comparison.json").read_text())
    ratios = []
    for r in data["rows"]:
        j = 1 + r["joint_delta_pct"] / 100
        ratios.append(j)
    logs = np.log(np.maximum(ratios, 1e-6))
    sigma = float(np.std(logs, ddof=1))
    observed = float(np.median(ratios) - 1)
    rng = np.random.default_rng(11)
    out = {"n": len(ratios), "sigma_log": round(sigma, 4),
           "observed_median": round(observed, 4),
           "alpha": 0.05, "criterion": "双侧 Wilcoxon，n=7 需 7 个差值同号，p=0.015625"}
    out["power_observed"] = round(power_all_same(len(ratios), -observed, sigma, rng=rng), 3)
    for delta in (0.10, 0.15, 0.20):
        out[f"power_delta_{int(delta * 100)}"] = round(
            power_all_same(7, delta, sigma, rng=rng), 3)
    # 80% 功效所需效应量（网格搜索）
    grid = np.arange(0.05, 0.61, 0.01)
    powers = [power_all_same(7, d, sigma, sims=5000, rng=rng) for d in grid]
    mde = None
    for d, p in zip(grid, powers):
        if p >= 0.8:
            mde = float(d)
            break
    out["mde_80pct_n7"] = round(mde, 3) if mde else None
    # 15% 效应在 80% 功效下所需样本量（n>7 用正态近似）
    from math import erf, sqrt
    def power_normal(n, d, s):
        return 0.5 * (1 + erf((sqrt(n) * d / s - 1.96) / sqrt(2)))
    need = None
    for n in range(8, 61):
        if power_normal(n, 0.15, sigma) >= 0.8:
            need = n
            break
    out["n_for_15pct_80pct"] = need
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (ROOT / "results/stage11/power.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
