#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 2 验收检查：测试集锁定、超时记录、请求与实际区分。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env, load_env_fixed  # noqa: E402
from ggqo.runner import run_case  # noqa: E402
from ggqo.splits import load_splits, split_of  # noqa: E402


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    env_fixed = load_env_fixed(ROOT / "configs" / "env_fixed.json")
    splits = load_splits(ROOT / "configs" / "splits.json")

    test_ids = [q for q, s in splits["splits"]["tpcds"].items() if s == "test"]
    test_q = test_ids[0]
    print("tpcds test id sample:", test_q, "split:", split_of(splits, "tpcds", test_q))

    blocked = None
    try:
        run_case(
            env=env, env_fixed=env_fixed, splits=splits,
            bench="tpcds", query_id=test_q, sql="SELECT 1",
            mode="native", reps=1,
        )
    except PermissionError as exc:
        blocked = str(exc)
    print("test lock:", "PASS" if blocked else "FAIL", blocked or "")

    timeout_rec = run_case(
        env=env, env_fixed=env_fixed, splits=splits,
        bench="tpch", query_id="demo_timeout", sql="SELECT pg_sleep(2)",
        mode="native", reps=1, gucs={"statement_timeout": "100ms"},
    )[0]
    print("timeout status:", timeout_rec["status"])
    print("timeout error:", (timeout_rec["error"] or "")[:120].replace("\n", " "))

    mismatch_rec = run_case(
        env=env, env_fixed=env_fixed, splits=splits,
        bench="tpch", query_id="demo_scan_agg",
        sql="SELECT count(*) FROM lineitem",
        mode="cpu", reps=1,
    )[0]
    print("cpu request gpu_nodes:", mismatch_rec["actual"]["summary"].get("gpu_nodes"),
          "match:", mismatch_rec["constraints"]["match"])

    out = {
        "test_lock": bool(blocked),
        "timeout_status": timeout_rec["status"],
        "cpu_match": mismatch_rec["constraints"]["match"],
    }
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
