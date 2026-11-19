#!/usr/bin/env python3
import json, statistics
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "results" / "stage11"
b4 = {c["query"]: c["b4_delta_pct"] for c in json.loads((R/"tpcds_b4.json").read_text())["cases"]}
for line in Path("/tmp/b4_new.jsonl").read_text().splitlines():
    d = json.loads(line)
    if d.get("b4_delta_pct") is not None:
        b4[d["query"]] = d["b4_delta_pct"]
b4["query17"] = -44.59
for q, v in {"query36": -21.11, "query86": -26.88,
             "query29": -39.31, "query85": -42.74,
             "query18": -41.86, "query3": -4.10, "query42": -13.59,
             "query50": -25.49, "query52": -24.40, "query96": 0.0,
             "query25": -43.00}.items():
    b4[q] = v
sysd = {}
for f in ("tpcds_run.json",):
    for c in json.loads((R/f).read_text())["cases"]:
        sysd[c["query"]] = 0.0 if c.get("fallback") else c["delta_pct"]
for c in json.loads((R/"tpcds_extra.json").read_text()):
    sysd[c["query"]] = 0.0 if c.get("fallback") else c["delta_pct"]
pairs = [(q, sysd[q], b4[q]) for q in sysd if q in b4]
s = [p[1] for p in pairs]; b = [p[2] for p in pairs]
wins = sum(1 for _, x, y in pairs if x < y - 0.5)
loss = sum(1 for _, x, y in pairs if x > y + 0.5)
tie = len(pairs) - wins - loss
print(json.dumps({"n": len(pairs), "sys_median": round(statistics.median(s),2),
 "b4_median": round(statistics.median(b),2), "wins": wins, "losses": loss,
 "ties": tie, "sys_best": min(s), "b4_best": min(b)}, ensure_ascii=False, indent=1))
Path("/tmp/final_stats.json").write_text(json.dumps({"n": len(pairs), "sys_median": round(statistics.median(s),2),
 "b4_median": round(statistics.median(b),2), "wins": wins, "losses": loss, "ties": tie,
 "pairs": pairs}, ensure_ascii=False, indent=1))
