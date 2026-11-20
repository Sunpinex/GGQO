#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：改进版 TPC-DS 评估的统计（中位下降、对 B4 的 Wilcoxon 与 Cliff's delta）。"""
from __future__ import annotations

import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/home/xsy/GGQO/repo")


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def wilcoxon_p(diffs):
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    n = len(nonzero)
    if n < 2:
        return None
    order = sorted(range(n), key=lambda i: abs(nonzero[i]))
    ranks = {}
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
    ties = Counter(round(abs(d), 12) for d in nonzero)
    tie_term = sum(t ** 3 - t for t in ties.values() if t > 1)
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
    data = json.loads((ROOT / "results/exp8_summary/tpcds_eval_improved.json").read_text())
    rows = []
    for c in data["cases"]:
        if c.get("delta_pct") is None:
            continue
        native = c["native_ms"]
        sys_pct = c["delta_pct"]
        b4_valid = [v for v in (c.get("b4") or {}).values() if v]
        if not b4_valid:
            continue
        b4_pct = round((min(b4_valid) / native - 1) * 100, 2)
        rows.append({"query": c["query"], "native_ms": native,
                     "sys_pct": sys_pct, "b4_pct": b4_pct,
                     "source": c.get("source"), "fallback": c.get("fallback")})
    sys_vals = [r["sys_pct"] for r in rows]
    b4_vals = [r["b4_pct"] for r in rows]
    diffs = [r["sys_pct"] - r["b4_pct"] for r in rows]
    out = {"n": len(rows),
           "sys_median_pct": round(statistics.median(sys_vals), 2),
           "b4_median_pct": round(statistics.median(b4_vals), 2),
           "median_diff_pct": round(statistics.median(diffs), 2),
           "wins": sum(1 for d in diffs if d < 0),
           "losses": sum(1 for d in diffs if d > 0),
           "ties": sum(1 for d in diffs if d == 0),
           "wilcoxon_p": wilcoxon_p(diffs),
           "cliffs_delta": cliffs_delta(sys_vals, b4_vals),
           "sys_le_15pct": sum(1 for v in sys_vals if v <= -15),
           "fallbacks": sum(1 for r in rows if r["fallback"]),
           "sources": dict(Counter(r["source"] for r in rows)),
           "rows": rows}
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False))
    (ROOT / "results/exp8_summary/improved_stats.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
