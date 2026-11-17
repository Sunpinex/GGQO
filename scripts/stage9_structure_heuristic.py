#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：升序结构启发式与实测最优的差距。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

TABLES = {
    3: ["customer", "orders", "lineitem"],
    5: ["customer", "orders", "lineitem", "supplier", "nation", "region"],
    10: ["customer", "orders", "lineitem", "nation"],
    19: ["part", "lineitem"],
}


def main() -> int:
    data = json.loads((ROOT / "results/stage9/structure_data.json").read_text())
    out = {"cases": []}
    for case in data["cases"]:
        q = case["query"]
        orders = [o for o in case["orders"] if o["ms"] is not None]
        if not orders:
            continue
        best = min(orders, key=lambda o: o["ms"])
        asc = next((o for o in orders if o["order"] == TABLES[q]), None)
        out["cases"].append({
            "query": q,
            "n_orders": len(orders),
            "best_order": best["order"], "best_ms": best["ms"],
            "ascending_ms": asc["ms"] if asc else None,
            "gap_pct": round((asc["ms"] / best["ms"] - 1) * 100, 2) if asc else None,
        })
        print(out["cases"][-1], flush=True)
    (ROOT / "results/stage9/structure_heuristic.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
