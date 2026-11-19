#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 8：逐层可注入性矩阵。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")
SQL = (QUERY_DIR / "tpch-03.sql").read_text().strip().rstrip(";")

CONTROLS = [
    ("baseline", [], "none", "none"),
    ("scan_device_cpu", ["SET pg_strom.device_map = 'scan:1=cpu'"], "device_map", "hard"),
    ("join_order", ["SET pg_strom.join_order = '2,1,3'"], "join_order", "hard"),
    ("parallel_off", ["SET max_parallel_workers_per_gather = 0"], "max_parallel", "hard"),
    ("cache_off", ["SET pg_strom.enable_gpucache = 'off'"], "enable_gpucache", "soft"),
    ("fusion_off", ["SET pg_strom.enable_gpupreagg = 'off'"], "enable_gpupreagg", "hard"),
    ("pinned_1mb", ["SET pg_strom.pinned_inner_buffer_threshold = '1MB'"],
     "pinned_threshold", "hard"),
]


def plan_hash(env, prelude):
    res = run_psql(env, "tpch", prelude + [f"EXPLAIN (FORMAT JSON) {SQL}"], timeout_s=120)
    if res.rc != 0:
        return None, res.err[:120]
    doc = json.loads(res.out)[0]["Plan"]
    struct = json.dumps(doc, sort_keys=True).encode()
    return hashlib.sha256(struct).hexdigest()[:12], None


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    base_hash, _ = plan_hash(env, base)
    n0, h0, _ = result_digest(env, "tpch", SQL, base)
    rows = []
    for name, stmts, mech, strength in CONTROLS:
        ph, err = plan_hash(env, base + stmts)
        try:
            n, h, _ = result_digest(env, "tpch", SQL, base + stmts)
            equal = h == h0
        except Exception:
            equal = False
        rows.append({"control": name, "mechanism": mech, "strength": strength,
                     "plan_changed": ph != base_hash if ph else None,
                     "result_equal": equal,
                     "result_risk": name == "pinned_1mb" and not equal,
                     "error": err})
    # 无开关的两类变量
    rows.append({"control": "algorithm_gpu_nestloop", "mechanism": "none", "strength": "unavailable",
                 "plan_changed": None, "result_equal": None,
                 "error": "GPU 嵌套循环仅在无哈希键时作为回退，无独立开关"})
    rows.append({"control": "build_side_swap", "mechanism": "none", "strength": "unavailable",
                 "plan_changed": None, "result_equal": None,
                 "error": "构建侧由规划器决定，无独立开关"})
    out = {"query": 3, "baseline_plan": base_hash,
           "baseline_rows": n0, "controls": rows}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    p = ROOT / "results/stage8"
    p.mkdir(parents=True, exist_ok=True)
    (p / "injectability.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                         encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
