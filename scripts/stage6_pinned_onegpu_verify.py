#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：单 GPU 下 Pinned 结果核对。"""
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
base.append("SET pg_strom.device_map = '0'")

n0, h0, _ = result_digest(env, "tpch", SQL, base)
out = {"native": {"digest": h0, "n": n0}}
for th in ("1MB", "64MB"):
    prelude = base + [f"SET pg_strom.pinned_inner_buffer_threshold = '{th}'"]
    n, h, _ = result_digest(env, "tpch", SQL, prelude)
    times = []
    for _ in range(2):
        res = run_psql(env, "tpch", prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {SQL}"], timeout_s=180)
        if res.rc == 0:
            times.append(json.loads(res.out)[0].get("Execution Time"))
    out[f"pinned_{th}"] = {"digest": h, "n": n, "equal": h == h0,
                           "ms": round(statistics.median(times), 1) if times else None}
print(json.dumps(out, ensure_ascii=False, indent=1))
(ROOT / "results/exp2_cost_model/pinned_onegpu.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
