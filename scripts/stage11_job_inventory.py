#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：JOB 113 条分类清点。"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOB_DIR = Path("/home/xsy/GGQO/job/queries")


def features(sql: str) -> dict:
    low = sql.lower()
    head = re.split(r"\bwhere\b", low, maxsplit=1)[0]
    from_part = re.split(r"\bfrom\b", head, maxsplit=1)[1] if "from" in head else ""
    joins = len(re.findall(r"\bjoin\b", from_part))
    commas = from_part.count(",")
    return {
        "subquery": bool(re.search(r"\(\s*select\b", low)),
        "exists": bool(re.search(r"\bexists\b", low)),
        "in_subquery": bool(re.search(r"\bin\s*\(\s*select\b", low)),
        "outer_join": bool(re.search(r"\b(left|right|full)\s+(outer\s+)?join\b", low)),
        "lateral": "lateral" in low,
        "union": bool(re.search(r"\bunion\b", low)),
        "tables": joins + commas + 1,
    }


def main() -> int:
    files = sorted(JOB_DIR.glob("job-*.sql"))
    out = {"total": len(files), "cases": [], "summary": {}}
    counts = {"simple": 0, "subquery": 0, "outer": 0, "lateral": 0, "union": 0}
    for f in files:
        sql = f.read_text()
        feat = features(sql)
        if feat["lateral"]:
            status, reason = "rejected", "外部引用（LATERAL）"
            counts["lateral"] += 1
        elif feat["union"]:
            status, reason = "rejected", "集合运算"
            counts["union"] += 1
        elif feat["subquery"] or feat["exists"]:
            status, reason = "rejected", "子查询/子计划过滤"
            counts["subquery"] += 1
        elif feat["outer_join"]:
            status, reason = "rejected", "外连接"
            counts["outer"] += 1
        else:
            status, reason = "simple", "无子查询与外连接的连接查询"
            counts["simple"] += 1
        out["cases"].append({"query": f.stem.replace("job-", ""),
                             "tables": feat["tables"], "status": status,
                             "reason": reason})
    out["summary"] = counts
    print(json.dumps(out["summary"], ensure_ascii=False))
    p = ROOT / "results/stage11"
    p.mkdir(parents=True, exist_ok=True)
    (p / "job_inventory.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
