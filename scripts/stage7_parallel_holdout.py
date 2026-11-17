#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 7：并行规则的留出验证与回退统计。"""
from __future__ import annotations

import json

PATH = "/home/xsy/GGQO/repo/results/stage7/parallel_features.json"
HOLDOUT = [1, 6, 11, 15, 19]


def main() -> int:
    d = json.load(open(PATH))
    cases = d["cases"]
    train = [c for c in cases if c["query"] not in HOLDOUT]
    hold = [c for c in cases if c["query"] in HOLDOUT]

    best = None
    vals = sorted({c["serial"]["max_rel_rows"] for c in train})
    ths = [(a + b) / 2 for a, b in zip(vals, vals[1:])] or [0]
    for th in ths:
        ok = sum(1 for c in train
                 if (c["serial"]["max_rel_rows"] >= th) == (c["actual_gain"] >= 0.05))
        acc = ok / len(train)
        cand = (acc, th)
        if best is None or cand > best:
            best = cand
    th = best[1]

    def decide(c):
        mr = c["serial"]["max_rel_rows"]
        if not mr or mr <= 0:
            return None  # 回退
        return mr >= th

    rows = []
    for c in hold:
        dec = decide(c)
        fallback = dec is None
        ms = c["parallel_ms"] if dec else c["serial_ms"]
        rows.append({"query": c["query"], "max_rel_rows": c["serial"]["max_rel_rows"],
                     "decision": "parallel" if dec else ("fallback" if fallback else "serial"),
                     "serial_ms": c["serial_ms"], "parallel_ms": c["parallel_ms"],
                     "chosen_ms": ms, "actual_gain": c["actual_gain"]})

    serial = sum(c["serial_ms"] for c in hold)
    par = sum(c["parallel_ms"] for c in hold)
    chosen = sum(r["chosen_ms"] for r in rows)
    fb = sum(1 for r in rows if r["decision"] == "fallback")
    out = {"trained_threshold": th, "train_accuracy": round(best[0], 3),
           "holdout": rows,
           "holdout_serial_ms": round(serial, 1),
           "holdout_parallel_ms": round(par, 1),
           "holdout_rule_ms": round(chosen, 1),
           "holdout_rule_vs_serial_pct": round((chosen / serial - 1) * 100, 2),
           "fallback_count": fb, "fallback_rate": round(fb / len(rows), 3)}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open("/home/xsy/GGQO/repo/results/stage7/parallel_holdout.json", "w"),
              ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
