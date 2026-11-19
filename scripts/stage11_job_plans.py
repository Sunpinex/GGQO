#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11：JOB 113 条计划级 GPU 可行性清点（不执行）。"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT / "src"))
from ggqo.config import load_env  # noqa: E402
from ggqo.db import run_psql  # noqa: E402

JOB_DIR = Path("/home/xsy/GGQO/job/queries")


def tables_of(sql: str) -> list[str]:
    head = re.split(r"\bwhere\b", sql, maxsplit=1, flags=re.I)[0]
    m = re.search(r"\bfrom\b(.*)", head, flags=re.I | re.S)
    if not m:
        return []
    out = []
    for item in m.group(1).split(","):
        tm = re.match(r"\s*([a-z_][a-z0-9_]*)", item.strip(), re.I)
        if tm:
            out.append(tm.group(1).lower())
    return out


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    files = sorted(JOB_DIR.glob("job-*.sql"))
    out = {"total": len(files), "cases": [], "summary": {}}
    gpu_queries = 0
    for f in files:
        sql = f.read_text().strip().rstrip(";")
        tabs = tables_of(sql)
        scan = ";".join(f"scan:{i + 1}=gpu" for i in range(len(tabs)))
        stmts = [f"SET pg_strom.device_map = '{scan}'", "SET statement_timeout='120s'"]
        res = run_psql(env, "job", stmts + [f"EXPLAIN (FORMAT JSON) {sql}"], timeout_s=300)
        ok = res.rc == 0
        gpu = json.dumps(res.out).count("Gpu") if ok else 0
        if gpu > 0:
            gpu_queries += 1
        out["cases"].append({"query": f.stem.replace("job-", ""), "tables": len(tabs),
                             "gpu_mentions": gpu, "ok": ok})
    out["summary"] = {"queries": len(files), "gpu_plan_queries": gpu_queries,
                      "non_gpu": len(files) - gpu_queries}
    print(json.dumps(out["summary"], ensure_ascii=False))
    p = ROOT / "results/stage11"
    p.mkdir(parents=True, exist_ok=True)
    (p / "job_plans.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
