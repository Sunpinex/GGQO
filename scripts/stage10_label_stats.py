#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 10：方向标签统计与值误差。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    data = json.loads((ROOT / "results/exp5_direction/direction_labels_v2.json").read_text())
    rows = []
    for case in data["cases"]:
        for p in case["pairs"]:
            if "error" in p:
                continue
            rows.append({"query": case["query"], **p})
    dec = [p for p in rows if not p["undecidable"]]
    correct = [p for p in dec if p["predicted_sign"] == p["actual_sign"]]
    same = [p for p in rows if p["predicted_sign"] == "same"]
    over = [p for p in rows
            if abs(p["predicted_delta"]) > 3 * max(1.0, abs(p["delta_ms"]))]
    rel_err = [abs(p["predicted_delta"] - p["delta_ms"]) / max(1.0, abs(p["delta_ms"]))
               for p in rows]
    by_block = {}
    for p in rows:
        b = by_block.setdefault(p["block"], {"n": 0, "decidable": 0, "correct": 0})
        b["n"] += 1
        if not p["undecidable"]:
            b["decidable"] += 1
            b["correct"] += int(p["predicted_sign"] == p["actual_sign"])
    out = {
        "pairs": len(rows),
        "decidable": len(dec),
        "decidable_rate": round(len(dec) / len(rows), 3),
        "sign_accuracy_decidable": round(len(correct) / max(1, len(dec)), 3),
        "predicted_same": len(same),
        "predicted_same_wrong": sum(1 for p in same if p["actual_sign"] != "same"),
        "gross_overestimate": len(over),
        "median_value_rel_error": round(statistics.median(rel_err), 3),
        "by_block": by_block,
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (ROOT / "results/exp5_direction/label_stats.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
