#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：CPU 回退清单统计。"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "results" / "stage5" / "labels_full_v2.jsonl"


def main() -> int:
    rows = [json.loads(l) for l in LABELS.read_text().splitlines() if l.strip()]
    stats = defaultdict(lambda: {"records": 0, "with_fallback": 0,
                                 "fallback_rows": 0, "max_fallback": 0})
    queries = defaultdict(lambda: {"records": 0, "with_fallback": 0, "fallback_rows": 0})
    for row in rows:
        key = (row["query"], row["config"])
        entry = stats[key]
        entry["records"] += 1
        value = row.get("fallback_rows") or 0
        if value > 0:
            entry["with_fallback"] += 1
            entry["fallback_rows"] += value
            entry["max_fallback"] = max(entry["max_fallback"], value)
        q = queries[row["query"]]
        q["records"] += 1
        if value > 0:
            q["with_fallback"] += 1
            q["fallback_rows"] += value

    table = [
        {"query": q, "config": c, **v,
         "share": round(v["with_fallback"] / v["records"], 3) if v["records"] else None}
        for (q, c), v in sorted(stats.items())
    ]
    out = {"by_query_config": table,
           "by_query": [{"query": q, **v,
                         "share": round(v["with_fallback"] / v["records"], 3)}
                        for q, v in sorted(queries.items())]}
    p = ROOT / "results" / "stage5" / "fallback_report.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for q, v in sorted(queries.items()):
        print(q, v)
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
