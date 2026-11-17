#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A+ 结构档补充：q10/q16/q21 三种顺序实测（四表）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo2.config import load_env  # noqa: E402
from ggqo2.db import run_psql  # noqa: E402
from ggqo2.plan import summarize  # noqa: E402

TPCH = Path("/home/xsy/GGQO/tpchgen/queries")


def run(env, prelude, sql):
    stmt = f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"
    res = run_psql(env, "tpch", prelude + [stmt], timeout_s=120)
    if res.rc != 0:
        return {"error": res.err.strip()[:100]}
    doc = json.loads(res.out)[0]
    s = summarize(doc["Plan"])
    return {"ms": doc.get("Execution Time"), "plan": s["plan_sha256"][:12],
            "gpu": s["gpu_nodes"]}


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = ["SET statement_timeout = '60s'"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()
    ]
    out = {}
    for num in (10, 16, 21):
        sql = (TPCH / f"tpch-{num:02d}.sql").read_text(encoding="utf-8")
        n = 4
        orders = {
            "forward": list(range(1, n + 1)),
            "reversed": list(range(n, 0, -1)),
            "rotated": list(range(2, n + 1)) + [1],
        }
        res = {}
        for name, order in orders.items():
            prelude = base + ["SET pg_strom.join_order = '" + ",".join(map(str, order)) + "'"]
            res[name] = run(env, prelude, sql)
            print(f"q{num}", name, res[name], flush=True)
        native = run(env, base, sql)
        vals = [v["ms"] for v in res.values() if "ms" in v]
        out[f"q{num}"] = {"orders": res, "native": native,
                          "amplification": round(max(vals) / min(vals), 3) if len(vals) >= 2 else None,
                          "gap": round(1 - min(vals) / native["ms"], 4)
                          if vals and native.get("ms") else None}
        print(f"q{num}", "native", native, "gap", out[f"q{num}"]["gap"], flush=True)

    p = ROOT / "results" / "stage4" / "joinorder_more2.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("written", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
