#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：Pinned 行格式重建的正确性与耗时。"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402

SQL = Path("/home/xsy/GGQO/tpchgen/queries/tpch-10.sql").read_text()
env = load_env(ROOT / "configs" / "server.yaml")
tuned = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
base = [f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]


def measure(prelude, reps=2):
    vals = []
    for _ in range(reps):
        res = run_psql(env, "tpch", base + prelude +
                       [f"EXPLAIN (ANALYZE, FORMAT JSON) {SQL}"], timeout_s=180)
        if res.rc != 0:
            return {"error": res.err.strip()[:120]}
        vals.append(json.loads(res.out)[0].get("Execution Time"))
    return {"ms": round(statistics.median(vals), 1)}


n0, h0, _ = result_digest(env, "tpch", SQL, base)
out = {"native": {"digest": h0, "n": n0, **measure([])}}
for th in ("1MB", "64MB"):
    prelude = [f"SET pg_strom.pinned_inner_buffer_threshold = '{th}'"]
    n, h, _ = result_digest(env, "tpch", SQL, base + prelude)
    out[f"pinned_{th}"] = {"digest": h, "n": n, "equal": h == h0, **measure(prelude)}
print(json.dumps(out, ensure_ascii=False, indent=1))
p = ROOT / "results" / "exp2_cost_model" / "pinned_verify.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("written", p)
