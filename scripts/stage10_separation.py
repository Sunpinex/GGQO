#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 10：多最优/非凸分离实验。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

NEAR_PCT = 3.0
PRED_PCT = 20.0


def main() -> int:
    data = json.loads((ROOT / "results/exp5_direction/direction_labels_v2.json").read_text())
    out = {"near_pct": NEAR_PCT, "pred_pct": PRED_PCT, "cases": [], "summary": {}}
    amb, multi = [], []
    for case in data["cases"]:
        q = case["query"]
        base = case["base_ms"]
        rows = [p for p in case["pairs"] if "error" not in p]
        for p in rows:
            if p["undecidable"] and abs(p["predicted_delta"]) > PRED_PCT / 100 * base:
                amb.append({"query": q, "block": p["block"],
                            "measured_relative": p["relative"],
                            "predicted_delta": p["predicted_delta"]})
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                dm = abs(a["variant_ms"] - b["variant_ms"]) / base
                dp = abs(a["predicted_delta"] - b["predicted_delta"]) / base
                if dm < NEAR_PCT / 100 and dp > PRED_PCT / 100:
                    multi.append({"query": q, "a": a["block"], "b": b["block"],
                                  "measured_diff_pct": round(dm * 100, 2),
                                  "predicted_diff_pct": round(dp * 100, 2)})
        out["cases"].append({"query": q, "base_ms": base,
                             "ambiguous": [a for a in amb if a["query"] == q],
                             "multi_optima": [m for m in multi if m["query"] == q]})
    out["summary"] = {"ambiguous_pairs": len(amb), "multi_optima_pairs": len(multi),
                      "queries": len(data["cases"])}
    print(json.dumps({"summary": out["summary"],
                      "ambiguous": amb, "multi": multi}, ensure_ascii=False, indent=1))
    (ROOT / "results/exp5_direction/separation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
