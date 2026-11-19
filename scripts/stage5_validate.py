#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：标签格式 v1 的校验入口（正确性、计划、回退）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.labels import (build_record, dump_schema, extract_metrics, new_run_id,  # noqa: E402
                          query_hash, validate_record, write_jsonl)
from ggqo.plan import summarize, walk  # noqa: E402

TPCH = Path("/home/xsy/GGQO/tpchgen/queries")
QUERIES = [("tpch_q5", 5, 6), ("tpch_q7", 7, 5), ("tpch_q8", 8, 7),
           ("tpch_q9", 9, 6), ("tpch_q10", 10, 4), ("tpch_q16", 16, 4)]


def configs_for(n: int) -> dict:
    fwd = ",".join(str(i) for i in range(1, n + 1))
    rev = ",".join(str(i) for i in range(n, 0, -1))
    rot = ",".join(str(i) for i in list(range(2, n + 1)) + [1])
    return {
        "native": ("native", [], {}),
        "cpu": ("device", ["SET pg_strom.force_device = 'cpu'"], {"pg_strom.force_device": "cpu"}),
        "gpu": ("device", ["SET pg_strom.force_device = 'gpu'"], {"pg_strom.force_device": "gpu"}),
        "order_fwd": ("structure", [f"SET pg_strom.join_order = '{fwd}'"], {"pg_strom.join_order": fwd}),
        "order_rev": ("structure", [f"SET pg_strom.join_order = '{rev}'"], {"pg_strom.join_order": rev}),
        "order_rot": ("structure", [f"SET pg_strom.join_order = '{rot}'"], {"pg_strom.join_order": rot}),
        "fusion_off": ("fusion", ["SET pg_strom.enable_fusion = off"], {"pg_strom.enable_fusion": "off"}),
        "par_off": ("parallel", ["SET max_parallel_workers_per_gather = 0"],
                    {"max_parallel_workers_per_gather": "0"}),
    }


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuned = json.loads((ROOT / "results/stage4/tuning_summary.json").read_text())
    base = ["SET statement_timeout = '60s'"] + [
        f"SET {k} = {v}" for k, v in tuned["configs"][tuned["best_config"]].items()]

    out_dir = ROOT / "results" / "stage5"
    dump_schema(out_dir / "label_schema_v1.json")
    run_id = new_run_id()
    records, problems = [], []

    for qid, num, n in QUERIES:
        sql = (TPCH / f"tpch-{num:02d}.sql").read_text(encoding="utf-8")
        qhash = query_hash(sql)
        baseline_n, baseline_hash, _ = result_digest(env, "tpch", sql, base)
        for name, (kind, prelude, settings) in configs_for(n).items():
            res = run_psql(env, "tpch", base + prelude +
                           [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=120)
            if res.rc != 0:
                record = build_record(
                    run_id=run_id, stage="stage5", query=qid, query_hash=qhash,
                    workload="tpch", scale="1", split="dev", config=name,
                    config_kind=kind, settings=settings, rep=1, warm=True,
                    concurrency_group=None, status="error",
                    error_class="exec", error_message=res.err.strip()[:200],
                    exec_ms=None, planning_ms=None, plan_sha256=None,
                    gpu_nodes=None, workers_planned=None, workers_launched=None,
                    total_cost=None, startup_cost=None, peak_mib=None,
                    result_n=None, result_hash=None, fusion_groups=None,
                    node_timings=None)
                problems.append({"query": qid, "config": name, "error": res.err[:120]})
                records.append(record)
                continue
            doc = json.loads(res.out)[0]
            plan = doc["Plan"]
            summary = summarize(plan)
            digest_n, digest_hash, _ = result_digest(env, "tpch", sql, base + prelude)
            if digest_hash != baseline_hash:
                problems.append({"query": qid, "config": name, "error": "result mismatch"})
            timings = []
            for node_id, node in walk(plan):
                if node.get("Actual Total Time") is None:
                    continue
                timings.append({"id": node_id, "type": node.get("Node Type"),
                                "provider": node.get("Custom Plan Provider"),
                                "ms": node.get("Actual Total Time"),
                                "loops": node.get("Actual Loops"),
                                "rows": node.get("Actual Rows")})
            record = build_record(
                run_id=run_id, stage="stage5", query=qid, query_hash=qhash,
                workload="tpch", scale="1", split="dev", config=name,
                config_kind=kind, settings=settings, rep=1, warm=True,
                concurrency_group=None, status="ok", error_class=None,
                error_message=None, exec_ms=doc.get("Execution Time"),
                planning_ms=doc.get("Planning Time"),
                plan_sha256=summary["plan_sha256"], gpu_nodes=summary["gpu_nodes"],
                workers_planned=summary["workers_planned"],
                workers_launched=summary["workers_launched"],
                total_cost=plan.get("Total Cost"),
                startup_cost=plan.get("Startup Cost"), peak_mib=None,
                result_n=digest_n, result_hash=digest_hash,
                fusion_groups=summary["fusion_groups"], node_timings=timings,
                **extract_metrics(plan))
            records.append(record)
            print(qid, name, record["exec_ms"], record["plan_sha256"][:12], flush=True)

    schema_errors = []
    for record in records:
        for err in validate_record(record):
            schema_errors.append({"query": record["query"], "config": record["config"],
                                  "error": err})
    write_jsonl(out_dir / "labels_v3.jsonl", records)
    report = {"run_id": run_id, "records": len(records),
              "schema_errors": schema_errors, "problems": problems,
              "unique_result_hashes": sorted({r["result_hash"] for r in records if r.get("result_hash")})}
    (out_dir / "validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("records", "schema_errors", "problems")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
