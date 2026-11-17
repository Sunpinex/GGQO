#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：配对主比较（B3、仅换代价模型、B4、联合搜索）。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUERIES = [3, 5, 6, 10, 12, 14, 19]


def main() -> int:
    b4 = {c["query"]: c for c in json.loads(
        (ROOT / "results/stage11/b4_baseline.json").read_text())["cases"]}
    model = {c["query"]: c for c in json.loads(
        (ROOT / "results/stage7/stage11_cost_model.json").read_text())["runs"]}
    joint = {c["query"]: c for c in json.loads(
        (ROOT / "results/stage9/coverage.json").read_text())["cases"]}
    rows = []
    for q in QUERIES:
        b = b4[q]
        m = model[q]
        j = joint[q]
        rows.append({
            "query": q,
            "b3_native": b["native_ms"],
            "b4_ms": b["b4_ms"], "b4_config": b["b4_config"],
            "b4_delta_pct": b["delta_pct"],
            "model_ms": m["model"]["ms"], "model_native": m["native"]["ms"],
            "model_delta_pct": m["delta_pct"],
            "joint_ms": j["final_ms"], "joint_native": j["native_ms"],
            "joint_delta_pct": j["final_delta_pct"],
            "joint_vs_b4_pct": round((j["final_ms"] / b["b4_ms"] - 1) * 100, 2),
            "joint_fallback": j["fallback"],
        })
    wins = sum(1 for r in rows if r["joint_delta_pct"] < r["b4_delta_pct"] - 0.5)
    ties = sum(1 for r in rows if abs(r["joint_delta_pct"] - r["b4_delta_pct"]) <= 0.5)
    losses = len(rows) - wins - ties
    from math import comb
    m = min(wins, losses)
    p_sign = min(1.0, 2 * sum(comb(len(rows), k) for k in range(m + 1)) / (2 ** len(rows)))
    out = {"rows": rows,
           "summary": {
               "median_b4_delta_pct": round(statistics.median(
                   r["b4_delta_pct"] for r in rows), 2),
               "median_model_delta_pct": round(statistics.median(
                   r["model_delta_pct"] for r in rows), 2),
               "median_joint_delta_pct": round(statistics.median(
                   r["joint_delta_pct"] for r in rows), 2),
               "joint_wins": wins, "ties": ties, "losses": losses,
               "sign_test_p": round(p_sign, 4),
               "comparison": "按各自原生的相对下降比较；绝对耗时受批次漂移影响",
           },
           "cost": {"b3_executions": 4 * len(rows),
                    "b4_executions": 16 * len(rows),
                    "model_executions": 8 * len(rows),
                    "joint_executions": 12 * len(rows)}}
    try:
        from scipy.stats import wilcoxon
        stat = wilcoxon([r["joint_delta_pct"] for r in rows],
                        [r["b4_delta_pct"] for r in rows])
        out["summary"]["wilcoxon_p"] = round(float(stat.pvalue), 4)
    except Exception as exc:
        out["summary"]["wilcoxon_p"] = None
        out["summary"]["wilcoxon_note"] = str(exc)[:80]
    print(json.dumps(out["summary"], ensure_ascii=False, indent=1))
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    (ROOT / "results/stage11/main_comparison.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
