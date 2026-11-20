#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11 补充：主比较的配对显著性检验（无 scipy，用正态近似）。

对 TPC-DS 31 条（19 + 12 两批）与 TPC-H 7 条，计算系统相对原生的下降与
B4 相对原生的下降，做配对 Wilcoxon 符号秩检验（含并列校正与连线校正）、
符号计数与 Cliff's delta。
结果：results/stage11/significance.json
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path("/home/xsy/GGQO/repo")


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def wilcoxon_p(diffs):
    """双侧 Wilcoxon 符号秩检验，正态近似 + 并列校正 + 连线校正。"""
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    n = len(nonzero)
    if n < 2:
        return None
    ranks = {}
    order = sorted(range(n), key=lambda i: abs(nonzero[i]))
    rank = 1
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(nonzero[order[j + 1]]) - abs(nonzero[order[i]])) < 1e-12:
            j += 1
        avg = (rank + (rank + (j - i))) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        rank += j - i + 1
        i = j + 1
    w_plus = sum(r for idx, r in ranks.items() if nonzero[idx] > 0)
    mu = n * (n + 1) / 4.0
    # 并列校正：相同绝对值的秩分组
    from collections import Counter
    tie_counts = Counter(round(abs(d), 12) for d in nonzero)
    tie_term = sum(t ** 3 - t for t in tie_counts.values() if t > 1)
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_term / 48.0
    if var <= 0:
        return None
    z = (w_plus - mu - 0.5) / math.sqrt(var)
    return round(min(1.0, 2 * (1 - normal_cdf(abs(z)))), 5)


def cliffs_delta(a, b):
    gt = lt = 0
    for x in a:
        for y in b:
            if x < y:
                gt += 1
            elif x > y:
                lt += 1
    n = len(a) * len(b)
    return round((gt - lt) / n, 4) if n else None


def main() -> int:
    run = json.loads((ROOT / "results/exp6_independent/tpcds_run.json").read_text())["cases"]
    extra = json.loads((ROOT / "results/exp6_independent/tpcds_extra.json").read_text())
    b4 = {c["query"]: c for c in
          json.loads((ROOT / "results/exp6_independent/tpcds_b4.json").read_text())["cases"]}
    extra_b4_path = ROOT / "results/exp6_independent/tpcds_b4_extra.json"
    if extra_b4_path.exists():
        for c in json.loads(extra_b4_path.read_text())["cases"]:
            if c.get("b4_delta_pct") is not None:
                b4[c["query"]] = c
    rows = []
    for r in run:
        native = r["native_ms"]
        final = native if r.get("fallback") else r["best_ms"]
        rows.append({"query": r["query"], "native_ms": native, "final_ms": final,
                     "sys_pct": round((final / native - 1) * 100, 2),
                     "fallback": bool(r.get("fallback"))})
    for r in extra:
        native = r["native_ms"]
        final = native if r.get("fallback") else r["best_ms"]
        rows.append({"query": r["query"], "native_ms": native, "final_ms": final,
                     "sys_pct": round((final / native - 1) * 100, 2),
                     "fallback": bool(r.get("fallback"))})
    excluded = [r["query"] for r in rows if r["query"] not in b4]
    rows = [r for r in rows if r["query"] in b4]
    for r in rows:
        r["b4_pct"] = b4[r["query"]]["b4_delta_pct"]
    diffs = [r["sys_pct"] - r["b4_pct"] for r in rows]
    sys_vals = [r["sys_pct"] for r in rows]
    b4_vals = [r["b4_pct"] for r in rows]
    tpch = json.loads((ROOT / "results/exp6_independent/main_comparison.json").read_text())["rows"]
    t_diffs = [r["joint_delta_pct"] - r["b4_delta_pct"] for r in tpch]
    out = {
        "tpcds": {
            "n": len(rows),
            "sys_median_pct": round(statistics.median(sys_vals), 2),
            "b4_median_pct": round(statistics.median(b4_vals), 2),
            "median_diff_pct": round(statistics.median(diffs), 2),
            "wins": sum(1 for d in diffs if d < 0),
            "losses": sum(1 for d in diffs if d > 0),
            "ties": sum(1 for d in diffs if d == 0),
            "wilcoxon_p": wilcoxon_p(diffs),
            "cliffs_delta": cliffs_delta(sys_vals, b4_vals),
            "excluded": excluded,
            "rows": rows,
        },
        "tpch": {
            "n": len(tpch),
            "sys_median_pct": round(statistics.median([r["joint_delta_pct"] for r in tpch]), 2),
            "b4_median_pct": round(statistics.median([r["b4_delta_pct"] for r in tpch]), 2),
            "median_diff_pct": round(statistics.median(t_diffs), 2),
            "wilcoxon_p": wilcoxon_p(t_diffs),
            "wins": sum(1 for d in t_diffs if d < 0),
            "losses": sum(1 for d in t_diffs if d > 0),
            "ties": sum(1 for d in t_diffs if d == 0),
        },
    }
    print(json.dumps({k: v for k, v in out["tpcds"].items() if k != "rows"},
                     ensure_ascii=False))
    print(json.dumps(out["tpch"], ensure_ascii=False))
    (ROOT / "results/exp6_independent/significance.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
