#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 8 组：汇总。读取前七组的结果，计算中位数、胜负与 Wilcoxon 符号秩检验。

结果写入 results/exp8_summary/summary.json。
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

R = ROOT / "results"


def load(rel: str):
    path = R / rel
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def wilcoxon(diffs: list[float]) -> dict:
    """Wilcoxon 符号秩检验，正态近似（含并列校正与连续性校正）。"""
    d = [x for x in diffs if x != 0]
    n = len(d)
    if n < 2:
        return {"n": n, "p": None}
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    mean = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24
    # 并列校正
    counts = {}
    for x in d:
        counts[abs(x)] = counts.get(abs(x), 0) + 1
    tie = sum(t ** 3 - t for t in counts.values())
    var -= tie / 48
    if var <= 0:
        return {"n": n, "p": None}
    z = (abs(w_plus - mean) - 0.5) / math.sqrt(var)
    p = 2 * (1 - 0.5 * (1 + math.erf(z / math.sqrt(2))))
    return {"n": n, "w_plus": round(w_plus, 1), "z": round(z, 3), "p": round(p, 6)}


def cliffs_delta(a: list[float], b: list[float]) -> float:
    wins = sum(1 for x in a for y in b if x < y)
    losses = sum(1 for x in a for y in b if x > y)
    total = len(a) * len(b)
    return round((wins - losses) / total, 4) if total else 0.0


def stats(pairs: list[tuple[str, float]], label: str) -> dict:
    vals = [v for _, v in pairs]
    return {
        "label": label,
        "n": len(vals),
        "median_pct": round(statistics.median(vals), 2) if vals else None,
        "mean_pct": round(statistics.fmean(vals), 2) if vals else None,
        "min_pct": round(min(vals), 2) if vals else None,
        "max_pct": round(max(vals), 2) if vals else None,
        "le_15": sum(1 for v in vals if v <= -15),
        "wilcoxon_vs_zero": wilcoxon(vals),
    }


def main() -> int:
    out: dict = {"experiments": {}}

    e1 = load("exp1_structure_gap/paired_gap.json")
    if e1:
        gaps = [(c["query"], c["gap"] * 100) for c in e1["cases"] if c.get("gap") is not None]
        out["experiments"]["exp1_structure_gap"] = stats(gaps, "结构档间隙（正为顺序更优）")

    e2 = {
        "residual": load("exp2_cost_model/residual.json"),
        "holdout": load("exp2_cost_model/holdout.json"),
        "solver": load("exp2_cost_model/solver.json"),
    }
    if e2["residual"]:
        out["experiments"]["exp2_cost_model"] = {
            "scan_median_rel_error": e2["residual"]["scan"].get("median_rel_error"),
            "scan_n": e2["residual"]["scan"].get("n"),
            "join_median_rel_error": e2["residual"]["join"].get("median_rel_error"),
            "join_n": e2["residual"]["join"].get("n"),
            "holdout_scan_errors": {k: v.get("rel_error") for k, v in
                                    (e2["holdout"] or {}).get("scan", {}).get("holdout", {}).items()},
            "solver": e2["solver"],
        }

    e3 = {"entry": load("exp3_injection/entry_runs.json"),
          "gain": load("exp3_injection/gain_rule.json")}
    if e3["entry"]:
        runs = e3["entry"].get("runs", [])
        deltas = []
        for c in runs:
            native = (c.get("native") or {}).get("ms")
            model = (c.get("model") or {}).get("ms")
            if native and model:
                deltas.append((str(c.get("query")), (model / native - 1) * 100))
        out["experiments"]["exp3_injection"] = {
            "entry": stats(deltas, "模型定价相对原生（同计划外）"),
            "fallback": sum(1 for c in runs if c.get("fallback")),
            "n": len(runs),
            "summary": e3["entry"].get("summary"),
            "gain_rule": e3["gain"],
        }

    e4 = load("exp4_joint_search/joint.json")
    if e4:
        cs = e4.get("cases", [])
        deltas = [(c.get("query"), c.get("final_delta_pct", 0.0)) for c in cs]
        out["experiments"]["exp4_joint_search"] = {
            "cases": len(cs),
            "fallback": sum(1 for c in cs if c.get("fallback")),
            "deltas": [c.get("final_delta_pct") for c in cs],
            "stats": stats(deltas, "联合搜索相对原生"),
        }

    e5 = {"four_systems": load("exp5_direction/four_systems.json"),
          "label_stats": load("exp5_direction/label_stats.json")}
    if e5["four_systems"]:
        out["experiments"]["exp5_direction"] = e5

    e6 = load("exp6_independent/independent_validation.json")
    if e6:
        cases = [c for c in e6["cases"] if c.get("sys_pct") is not None]
        sys_pct = [(c["query"], c["sys_pct"]) for c in cases]
        diff = [(c["query"], c["sys_pct"] - c["b4_pct"]) for c in cases
                if c.get("b4_pct") is not None]
        out["experiments"]["exp6_independent"] = {
            "reps": e6.get("reps"),
            "n": len(cases),
            "system_vs_native": stats(sys_pct, "独立集系统相对原生"),
            "system_minus_b4": stats(diff, "系统相对 B4 的差"),
            "wins_vs_b4": sum(1 for c in cases if c.get("b4_pct") is not None
                              and c["sys_pct"] < c["b4_pct"]),
            "losses_vs_b4": sum(1 for c in cases if c.get("b4_pct") is not None
                                and c["sys_pct"] > c["b4_pct"]),
            "cliffs_delta_vs_b4": cliffs_delta(
                [c["sys_pct"] for c in cases], [c["b4_pct"] for c in cases]),
        }

    e7 = load("exp7_grid/grid_eval_independent.json")
    if e7:
        cs = [c for c in e7["cases"] if c.get("grid_pct") is not None]
        gp = [(c["query"], c["grid_pct"]) for c in cs]
        diff = [(c["query"], c["grid_pct"] - c["b4_pct"]) for c in cs
                if c.get("b4_pct") is not None]
        pilot = load("exp7_grid/grid_pilot.json")
        pilot_q = {c["query"] for c in (pilot or {}).get("cases", [])}
        strict = [(q, v) for q, v in gp if q not in pilot_q]
        out["experiments"]["exp7_grid"] = {
            "n": len(cs),
            "grid_vs_native": stats(gp, "放置网格相对原生"),
            "grid_minus_b4": stats(diff, "网格相对 B4 的差"),
            "wins_vs_b4": sum(1 for c in cs if c["grid_pct"] < c["b4_pct"]),
            "losses_vs_b4": sum(1 for c in cs if c["grid_pct"] > c["b4_pct"]),
            "cliffs_delta_vs_b4": cliffs_delta([c["grid_pct"] for c in cs],
                                               [c["b4_pct"] for c in cs]),
            "strict_excluding_pilot": {
                "pilot_queries": sorted(pilot_q),
                "grid_vs_native": stats(strict, "严格未见（剔除试点）"),
                "n": len(strict),
            },
        }

    path = R / "exp8_summary"
    path.mkdir(parents=True, exist_ok=True)
    (path / "summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
