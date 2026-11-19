#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：按阶段 6 条件复测 Pinned，再叠加设备强制。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    sql = (QUERY_DIR / "tpch-03.sql").read_text().strip().rstrip(";")
    n0, h0, _ = result_digest(env, "tpch", sql, base)
    out = {"baseline": {"n": n0, "digest": h0}, "cases": []}
    variants = {
        "threshold_only": [],
        "device_forced": ["SET pg_strom.device_map = "
                          "'scan:1=gpu;scan:2=gpu;scan:3=gpu;join:1,2=gpu;join:1,2,3=gpu'",
                          "SET pg_strom.join_order = '1,2,3'"],
    }
    for name, extra in variants.items():
        for th in ("0", "1MB", "16MB", "64MB"):
            prelude = base + extra + [f"SET pg_strom.pinned_inner_buffer_threshold = '{th}'"]
            try:
                n, h, _ = result_digest(env, "tpch", sql, prelude)
                res = run_psql(env, "tpch", prelude +
                               [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240)
                ms = round(json.loads(res.out)[0]["Execution Time"], 1) if res.rc == 0 else None
                out["cases"].append({"variant": name, "threshold": th, "n": n,
                                     "equal": h == h0, "ms": ms})
            except Exception as exc:
                out["cases"].append({"variant": name, "threshold": th,
                                     "error": str(exc)[:120]})
            print(out["cases"][-1], flush=True)
    p = ROOT / "results/stage9/pinned_retest.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
