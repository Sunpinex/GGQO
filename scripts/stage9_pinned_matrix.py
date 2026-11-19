#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：Pinned 触发矩阵。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.labels import plan_pinned  # noqa: E402

QUERY_DIR = Path("/home/xsy/GGQO/tpchgen/queries")


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuning = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = [f"SET {k} = {v}" for k, v in tuning["configs"][tuning["best_config"]].items()]
    sql = (QUERY_DIR / "tpch-03.sql").read_text().strip().rstrip(";")
    n0, h0, _ = result_digest(env, "tpch", sql, base)
    out = {"baseline": {"n": n0, "digest": h0}, "cases": []}
    for workers in (0, 2):
        for th in ("1MB", "2MB", "4MB", "8MB", "15MB", "16MB"):
            prelude = base + [f"SET max_parallel_workers_per_gather = {workers}",
                              f"SET pg_strom.pinned_inner_buffer_threshold = '{th}'"]
            try:
                n, h, _ = result_digest(env, "tpch", sql, prelude)
                res = run_psql(env, "tpch", prelude +
                               [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=240)
                if res.rc != 0:
                    raise RuntimeError(res.err.strip()[:100])
                doc = json.loads(res.out)[0]
                out["cases"].append({"workers": workers, "threshold": th,
                                     "equal": h == h0, "pinned": plan_pinned(doc["Plan"]),
                                     "ms": round(doc["Execution Time"], 1)})
            except Exception as exc:
                out["cases"].append({"workers": workers, "threshold": th,
                                     "error": str(exc)[:100]})
            print(out["cases"][-1], flush=True)
    p = ROOT / "results/stage9/pinned_matrix.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
