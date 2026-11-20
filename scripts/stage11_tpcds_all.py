#!/usr/bin/env python3
"""阶段 11：TPC-DS 31 条合并统计。"""
import json, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
a = json.loads((ROOT / "results/exp6_independent/tpcds_run.json").read_text())["cases"]
b = json.loads((ROOT / "results/exp6_independent/tpcds_extra.json").read_text())
rows = []
for c in a + b:
    if c.get("fallback"):
        rows.append({"query": c["query"], "delta": 0.0, "fallback": True})
    else:
        rows.append({"query": c["query"], "delta": c["delta_pct"], "fallback": False})
d = [r["delta"] for r in rows]
kept = [r for r in rows if not r["fallback"]]
out = {"total": len(rows), "kept": len(kept), "fallback": len(rows) - len(kept),
       "median_final": round(statistics.median(d), 2),
       "median_kept": round(statistics.median([r["delta"] for r in kept]), 2) if kept else None,
       "best": min(d), "worst_final": max(d), "rows": rows}
print(json.dumps(out, ensure_ascii=False, indent=1))
(ROOT / "results/exp6_independent/tpcds_all.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
