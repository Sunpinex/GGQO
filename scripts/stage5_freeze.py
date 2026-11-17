#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：冻结基线定义并在开发集预演。"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "results" / "stage5" / "labels_v2.jsonl"
COVERAGE = ROOT / "results" / "stage5" / "coverage.json"


def main() -> int:
    labels = [json.loads(l) for l in LABELS.read_text().splitlines() if l.strip()]
    coverage = json.loads(COVERAGE.read_text())
    queries = ["tpch_q5", "tpch_q7", "tpch_q8", "tpch_q9", "tpch_q10", "tpch_q16"]
    out = {}
    for qid in queries:
        rows = [r for r in labels if r["query"] == qid and r["status"] == "ok"]
        med = {}
        for cfg in ("native", "cpu", "gpu", "par_off", "fusion_off",
                    "order_fwd", "order_rev", "order_rot"):
            vals = [r["exec_ms"] for r in rows if r["config"] == cfg]
            if vals:
                med[cfg] = round(statistics.median(vals), 1)
        no_order = min(med[c] for c in ("cpu", "gpu", "par_off", "fusion_off") if c in med)
        oracle_cfg = min(med, key=lambda k: med[k])
        adaptive = coverage[qid]["adaptive"]
        out[qid] = {
            "native": med["native"],
            "cpu": med["cpu"],
            "gpu": med["gpu"],
            "strong_decoupling": no_order,
            "adaptive": adaptive["final_ms"],
            "adaptive_pick": adaptive["picked"],
            "oracle": med[oracle_cfg],
            "oracle_config": oracle_cfg,
            "decoupling_vs_native": round(1 - no_order / med["native"], 4),
            "adaptive_vs_native": round(1 - adaptive["final_ms"] / med["native"], 4),
            "oracle_vs_native": round(1 - med[oracle_cfg] / med["native"], 4),
        }
        print(qid, out[qid], flush=True)

    p = ROOT / "results" / "stage5" / "baseline_suite.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
