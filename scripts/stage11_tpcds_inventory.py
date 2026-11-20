#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：TPC-DS 99 条查询结构分类。"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent.parent / "data" / "tpcds_queries"


def main() -> int:
    files = sorted(SRC.glob("query*.sql"))
    out = {"total": len(files), "cases": [], "summary": {}}
    counts = {"simple": 0, "cte": 0, "subquery": 0, "outer": 0, "union": 0}
    for f in files:
        sql = f.read_text()
        low = sql.lower()
        cte = bool(re.search(r"\bwith\b\s+\w+\s+as\s*\(", low))
        sub = bool(re.search(r"\(\s*select\b", low))
        outer = bool(re.search(r"\b(left|right|full)\s+(outer\s+)?join\b", low))
        union = bool(re.search(r"\bunion\b", low))
        if cte:
            status, reason = "rejected", "公共表表达式"
            counts["cte"] += 1
        elif sub:
            status, reason = "rejected", "子查询"
            counts["subquery"] += 1
        elif outer:
            status, reason = "rejected", "外连接"
            counts["outer"] += 1
        elif union:
            status, reason = "rejected", "集合运算"
            counts["union"] += 1
        else:
            status, reason = "simple", "简单连接"
            counts["simple"] += 1
        out["cases"].append({"query": f.stem, "status": status, "reason": reason})
    out["summary"] = counts
    print(json.dumps(out["summary"], ensure_ascii=False))
    p = ROOT / "results/exp6_independent"
    p.mkdir(parents=True, exist_ok=True)
    (p / "tpcds_inventory.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
