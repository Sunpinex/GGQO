#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：全测试集覆盖与正确性清点。"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
SUPPORTED = {3, 5, 6, 10, 12, 14, 19}


def features(sql: str):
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
    cov = json.loads((ROOT / "results/stage9/coverage.json").read_text())
    cov_by_q = {c["query"]: c for c in cov["cases"]}
    job = json.loads((ROOT / "results/stage10/job_eval.json").read_text())
    out = {"tpch": [], "job": [], "summary": {}}
    counts = {"tested": 0, "untested_possible": 0, "rejected": 0}
    for q in range(1, 23):
        path = QUERY_DIR / f"tpch-{q:02d}.sql"
        if not path.exists():
            continue
        sql = path.read_text()
        f = features(sql)
        rec = {"query": q, "features": f}
        if q in SUPPORTED:
            c = cov_by_q.get(q, {})
            rec.update({
                "status": "tested",
                "native_ms": c.get("native_ms"),
                "final_ms": c.get("final_ms"),
                "delta_pct": c.get("final_delta_pct"),
                "fallback": c.get("fallback"),
                "result_equal": c.get("result_equal"),
                "plan_verified": c.get("plan_verified"),
                "fusion": c.get("fusion_flag"), "preagg": c.get("preagg"),
                "pinned": c.get("pinned_setting"),
            })
            counts["tested"] += 1
        elif f["outer_join"] and not (f["subquery"] or f["lateral"]):
            rec.update({"status": "untested_possible",
                        "reason": "左连接在阶段 8 支持空间内，但未纳入阶段 9 覆盖集"})
            counts["untested_possible"] += 1
        elif f["lateral"]:
            rec.update({"status": "rejected", "reason": "外部引用（LATERAL）"})
            counts["rejected"] += 1
        elif f["subquery"] or f["exists"]:
            rec.update({"status": "rejected", "reason": "子查询/子计划过滤"})
            counts["rejected"] += 1
        elif f["union"]:
            rec.update({"status": "rejected", "reason": "集合运算"})
            counts["rejected"] += 1
        elif f["tables"] == 1:
            rec.update({"status": "untested_possible",
                        "reason": "单表查询，未纳入阶段 9 覆盖集"})
            counts["untested_possible"] += 1
        else:
            rec.update({"status": "untested_possible", "reason": "未纳入阶段 9 覆盖集"})
            counts["untested_possible"] += 1
        out["tpch"].append(rec)
    for c in job["cases"]:
        out["job"].append({"query": c["query"], "native_ms": c["native_ms"],
                           "gpu_nodes": c.get("max_gpu_nodes", 0),
                           "fallback": c.get("fallback"), "verified": c.get("verified", 0)})
    out["summary"] = {"tpch_total": len(out["tpch"]), **counts,
                      "job_total": len(out["job"]),
                      "job_fallback": sum(1 for c in out["job"] if c["fallback"])}
    print(json.dumps(out["summary"], ensure_ascii=False))
    for r in out["tpch"]:
        print(json.dumps(r, ensure_ascii=False))
    p = ROOT / "results/stage11"
    p.mkdir(parents=True, exist_ok=True)
    (p / "inventory.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
