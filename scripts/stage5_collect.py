#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：全量开发集标签采集（v1 格式）。"""
from __future__ import annotations

import json
import random
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.labels import (build_record, extract_metrics, new_run_id, query_hash,  # noqa: E402
                          validate_record)
from ggqo.plan import summarize, walk  # noqa: E402

TPCH = Path("/home/xsy/GGQO/tpchgen/queries")
QUERIES = [("tpch_q5", 5, 6), ("tpch_q7", 7, 5), ("tpch_q8", 8, 7),
           ("tpch_q9", 9, 6), ("tpch_q10", 10, 4), ("tpch_q16", 16, 4)]
REPS = 5


class GpuSampler:
    def __init__(self, interval_ms: int = 20):
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
             "-i", "0", "-lms", str(interval_ms)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.peak = 0
        self.base = 0
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        first = True
        for line in self.proc.stdout:
            if self._stop:
                break
            try:
                value = int(line.strip())
            except ValueError:
                continue
            if first:
                self.base = value
                first = False
            self.peak = max(self.peak, value)

    def stop(self):
        self._stop = True
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self._thread.join(timeout=3)
        return max(0, self.peak - self.base)


def configs_for(n: int, qid: str) -> dict:
    fwd = ",".join(str(i) for i in range(1, n + 1))
    rev = ",".join(str(i) for i in range(n, 0, -1))
    rot = ",".join(str(i) for i in list(range(2, n + 1)) + [1])
    cfg = {
        "native": ("native", [], {}),
        "cpu": ("device", ["SET pg_strom.force_device = 'cpu'"], {"pg_strom.force_device": "cpu"}),
        "gpu": ("device", ["SET pg_strom.force_device = 'gpu'"], {"pg_strom.force_device": "gpu"}),
        "order_fwd": ("structure", [f"SET pg_strom.join_order = '{fwd}'"], {"pg_strom.join_order": fwd}),
        "order_rev": ("structure", [f"SET pg_strom.join_order = '{rev}'"], {"pg_strom.join_order": rev}),
        "order_rot": ("structure", [f"SET pg_strom.join_order = '{rot}'"], {"pg_strom.join_order": rot}),
        "fusion_off": ("fusion", ["SET pg_strom.enable_fusion = off"], {"pg_strom.enable_fusion": "off"}),
        "par_off": ("parallel", ["SET max_parallel_workers_per_gather = 0"],
                    {"max_parallel_workers_per_gather": "0"}),
        "gpucache_off": ("cache", ["SET pg_strom.enable_gpucache = off"],
                         {"pg_strom.enable_gpucache": "off"}),
        "scan_cpu": ("device_map", ["SET pg_strom.device_map = 'scan:1=cpu'"],
                     {"pg_strom.device_map": "scan:1=cpu"}),
    }
    if qid in ("tpch_q5", "tpch_q9", "tpch_q10"):
        cfg["pinned"] = ("memory",
                         ["SET pg_strom.pinned_inner_buffer_threshold = '64MB'"],
                         {"pg_strom.pinned_inner_buffer_threshold": "64MB"})
    return cfg


def main() -> int:
    env = load_env(ROOT / "configs" / "server.yaml")
    tuned = json.loads((ROOT / "results/exp1_structure_gap/tuning_summary.json").read_text())
    tuned_gucs = tuned["configs"][tuned["best_config"]]
    base = ["SET statement_timeout = '60s'",
            "SET pg_strom.explain_developer_mode = on"] + [
        f"SET {k} = {v}" for k, v in tuned_gucs.items()]

    run_id = new_run_id()
    out = ROOT / "results" / "stage5" / "labels_full_v3.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261118)
    records, problems = [], []
    started = time.time()

    with out.open("w", encoding="utf-8") as fh:
        for rep in range(1, REPS + 1):
            for qid, num, n in QUERIES:
                sql = (TPCH / f"tpch-{num:02d}.sql").read_text(encoding="utf-8")
                qhash = query_hash(sql)
                items = list(configs_for(n, qid).items())
                rng.shuffle(items)
                for name, (kind, prelude, settings) in items:
                    if name == "pinned" and rep > 2:
                        continue
                    sampler = GpuSampler()
                    t0 = time.time()
                    res = run_psql(env, "tpch", base + prelude +
                                   [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"], timeout_s=120)
                    wall_ms = round((time.time() - t0) * 1000, 1)
                    peak = sampler.stop()
                    if res.rc != 0:
                        record = build_record(
                            run_id=run_id, stage="stage5", query=qid, query_hash=qhash,
                            workload="tpch", scale="1", split="dev", config=name,
                            config_kind=kind, settings={**tuned_gucs, **settings},
                            rep=rep, warm=rep > 1, concurrency_group=None,
                            status="error", error_class="exec",
                            error_message=res.err.strip()[:200], exec_ms=None,
                            planning_ms=None, plan_sha256=None, gpu_nodes=None,
                            workers_planned=None, workers_launched=None,
                            total_cost=None, startup_cost=None, peak_mib=peak,
                            result_n=None, result_hash=None, fusion_groups=None,
                            node_timings=None, transfer_bytes=None,
                            fallback_rows=None, pinned_used=None,
                            managed_memory=None, intra_overlap_ms=None,
                            fusion_map=None)
                        problems.append({"query": qid, "config": name, "error": res.err[:100]})
                    else:
                        doc = json.loads(res.out)[0]
                        plan = doc["Plan"]
                        summary = summarize(plan)
                        timings = [{"id": i, "type": node.get("Node Type"),
                                    "provider": node.get("Custom Plan Provider"),
                                    "ms": node.get("Actual Total Time"),
                                    "loops": node.get("Actual Loops"),
                                    "rows": node.get("Actual Rows")}
                                   for i, node in walk(plan)
                                   if node.get("Actual Total Time") is not None]
                        n_rows = digest = None
                        if doc.get("Execution Time", 1e9) <= 2000:
                            n_rows, digest, _ = result_digest(env, "tpch", sql, base + prelude)
                        record = build_record(
                            run_id=run_id, stage="stage5", query=qid, query_hash=qhash,
                            workload="tpch", scale="1", split="dev", config=name,
                            config_kind=kind, settings={**tuned_gucs, **settings},
                            rep=rep, warm=rep > 1, concurrency_group=None,
                            status="ok", error_class=None, error_message=None,
                            exec_ms=doc.get("Execution Time"),
                            planning_ms=doc.get("Planning Time"),
                            plan_sha256=summary["plan_sha256"],
                            gpu_nodes=summary["gpu_nodes"],
                            workers_planned=summary["workers_planned"],
                            workers_launched=summary["workers_launched"],
                            total_cost=plan.get("Total Cost"),
                            startup_cost=plan.get("Startup Cost"), peak_mib=peak,
                            result_n=n_rows, result_hash=digest,
                            fusion_groups=summary["fusion_groups"],
                            node_timings=timings, **extract_metrics(plan))
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fh.flush()
                    records.append(record)
                    if len(records) % 25 == 0:
                        print(qid, name, rep, record["status"], record["exec_ms"],
                              peak, flush=True)

    schema_errors = [e for r in records for e in validate_record(r)]
    medians = {}
    for qid, _, _ in QUERIES:
        medians[qid] = {}
        for name in configs_for(6).keys() if False else [
                "native", "cpu", "gpu", "order_fwd", "order_rev", "order_rot",
                "fusion_off", "par_off", "gpucache_off", "scan_cpu", "pinned"]:
            vals = [r["exec_ms"] for r in records
                    if r["query"] == qid and r["config"] == name and r["status"] == "ok"]
            if vals:
                medians[qid][name] = round(statistics.median(vals), 1)
    summary = {"run_id": run_id, "records": len(records), "reps": REPS,
               "elapsed_s": round(time.time() - started, 1),
               "schema_errors": schema_errors, "problems": problems,
               "medians": medians}
    (ROOT / "results" / "stage5" / "labels_full_v3_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"records": len(records), "elapsed_s": summary["elapsed_s"],
                      "problems": len(problems), "schema_errors": len(schema_errors)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
