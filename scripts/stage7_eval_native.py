#!/usr/bin/env python3
"""阶段 7 步骤 7.2：在 44 条锁定查询上执行原生代价竞争实测（无强制设备映射）。

对比 5 组配置（交错重复 3 次，每次前暖机，核对结果摘要与回退率）：
  - native_default_0 : cost_adapter=off, 默认 GUC, w=0
  - prefer_gpu_0     : cost_adapter=off, 阶段 5 冻结调参配置 (gpu_*_cost=0), w=0
  - model_0          : cost_adapter=model, hardware_config.json, w=0
  - native_default_2 : cost_adapter=off, 默认 GUC, w=2
  - model_2          : cost_adapter=model, hardware_config.json, w=2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ggqo.config import load_env  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.plan import logical_plan, plan_hash  # noqa: E402
from stage7_verify_adapter import check_projection_and_tracker, parse_audit  # noqa: E402

HW_CONFIG_PATH = ROOT / "configs" / "hardware_config.json"
EVAL_PATH = ROOT / "configs" / "stage5_evaluation.json"
SPLITS_PATH = ROOT / "configs" / "splits.json"
NATIVE_CFG_PATH = ROOT / "configs" / "stage5_native.json"
CPU_REF_PATH = ROOT / "results" / "stage5" / "frozen" / "cpu-reference.jsonl"

ARM_NAMES = [
    "native_default_0",
    "prefer_gpu_0",
    "model_0",
    "native_default_2",
    "model_2",
    "model_2_par",
]


def query_sql_path(bench: str, qid: str) -> Path:
    if bench == "tpch":
        return ROOT / "data" / "tpch_queries" / f"tpch-{int(qid):02d}.sql"
    if bench == "tpcds":
        return ROOT / "data" / "tpcds_queries" / f"query{int(qid)}.sql"
    if bench == "job":
        return ROOT / "data" / "job_queries" / f"job-{int(qid):03d}.sql"
    raise ValueError(f"unknown bench: {bench}")


def arm_prelude(arm: str, *, timeout_s: int, audit: bool = False) -> list[str]:
    common = [
        f"SET statement_timeout = '{timeout_s}s'",
        "SET jit = off",
        "SET pg_strom.enabled = on",
        "SET pg_strom.cpu_fallback = off",
        "SET pg_strom.pinned_inner_buffer_threshold = 0",
    ]
    if arm == "native_default_0":
        extra = [
            "SET pg_strom.cost_adapter = off",
            "SET max_parallel_workers_per_gather = 0",
            "SET pg_strom.gpu_setup_cost = 100",
            "SET pg_strom.gpu_tuple_cost = 0.01",
            "SET pg_strom.gpu_operator_cost = 0.00015625",
        ]
    elif arm == "prefer_gpu_0":
        extra = [
            "SET pg_strom.cost_adapter = off",
            "SET max_parallel_workers_per_gather = 0",
            "SET pg_strom.gpu_setup_cost = 0",
            "SET pg_strom.gpu_tuple_cost = 0",
            "SET pg_strom.gpu_operator_cost = 0",
        ]
    elif arm == "model_0":
        extra = [
            "SET pg_strom.cost_adapter = model",
            f"SET pg_strom.cost_model_config = '{HW_CONFIG_PATH}'",
            "SET max_parallel_workers_per_gather = 0",
            "SET pg_strom.gpu_setup_cost = 100",
            "SET pg_strom.gpu_tuple_cost = 0.01",
            "SET pg_strom.gpu_operator_cost = 0.00015625",
        ]
    elif arm == "native_default_2":
        extra = [
            "SET pg_strom.cost_adapter = off",
            "SET max_parallel_workers_per_gather = 2",
            "SET pg_strom.gpu_setup_cost = 100",
            "SET pg_strom.gpu_tuple_cost = 0.01",
            "SET pg_strom.gpu_operator_cost = 0.00015625",
        ]
    elif arm == "model_2":
        extra = [
            "SET pg_strom.cost_adapter = model",
            f"SET pg_strom.cost_model_config = '{HW_CONFIG_PATH}'",
            "SET max_parallel_workers_per_gather = 2",
            "SET pg_strom.gpu_setup_cost = 100",
            "SET pg_strom.gpu_tuple_cost = 0.01",
            "SET pg_strom.gpu_operator_cost = 0.00015625",
        ]
    elif arm == "model_2_par":
        extra = [
            "SET pg_strom.cost_adapter = model",
            f"SET pg_strom.cost_model_config = '{HW_CONFIG_PATH}'",
            "SET max_parallel_workers_per_gather = 2",
            "SET parallel_setup_cost = 0",
            "SET parallel_tuple_cost = 0",
            "SET min_parallel_table_scan_size = 0",
            "SET min_parallel_index_scan_size = 0",
            "SET pg_strom.gpu_setup_cost = 100",
            "SET pg_strom.gpu_tuple_cost = 0.01",
            "SET pg_strom.gpu_operator_cost = 0.00015625",
        ]
    else:
        raise ValueError(f"unknown arm: {arm}")
    if audit:
        extra.append("SET pg_strom.cost_adapter_audit = on")
    return common + extra


def extract_signatures(plan: dict[str, Any]) -> dict[str, Any]:
    """Separate device-agnostic join/scan structure signature from device placement signature."""
    lp = logical_plan(plan)
    ops = lp.get("operators", [])

    def norm_ops(include_device: bool) -> dict[str, Any]:
        joins = []
        scans = []
        aggs = []
        for op in ops:
            kind = op.get("kind")
            if kind == "join":
                in_al = [sorted(x) for x in (op.get("input_aliases") or [])]
                item = {
                    "aliases": sorted(op.get("aliases") or []),
                    "inputs": in_al,
                    "alg": str(op.get("algorithm") or ""),
                    "join_type": str(op.get("join_type") or ""),
                    "build": sorted(op.get("build_aliases") or []),
                }
                if include_device:
                    item["device"] = op.get("device")
                joins.append(item)
            elif kind == "scan":
                item = {
                    "aliases": sorted(op.get("aliases") or []),
                    "rel": str(op.get("relation") or ""),
                }
                if include_device:
                    item["device"] = op.get("device")
                    item["alg"] = str(op.get("algorithm") or op.get("physical_provider") or "")
                scans.append(item)
            elif kind == "aggregate":
                item = {"aliases": sorted(op.get("aliases") or [])}
                if include_device:
                    item["device"] = op.get("device")
                aggs.append(item)
        joins.sort(key=lambda x: (len(x["aliases"]), x["aliases"], x["inputs"], x["alg"]))
        scans.sort(key=lambda x: (x["aliases"], x["rel"]))
        aggs.sort(key=lambda x: (len(x["aliases"]), x["aliases"]))
        return {"joins": joins, "scans": scans, "aggs": aggs}

    struct_obj = norm_ops(include_device=False)
    dev_obj = norm_ops(include_device=True)
    struct_sha = hashlib.sha256(json.dumps(struct_obj, sort_keys=True).encode()).hexdigest()[:16]
    dev_sha = hashlib.sha256(json.dumps(dev_obj, sort_keys=True).encode()).hexdigest()[:16]

    # Collect scan methods & GPU providers
    providers: dict[str, int] = {}
    gpu_nodes = 0
    workers_planned = 0
    workers_launched = 0

    def walk(n: dict[str, Any]) -> None:
        nonlocal gpu_nodes, workers_planned, workers_launched
        prov = n.get("Custom Plan Provider")
        if prov and str(prov).startswith("Gpu"):
            gpu_nodes += 1
            providers[prov] = providers.get(prov, 0) + 1
        workers_planned = max(workers_planned, int(n.get("Workers Planned", 0) or 0))
        workers_launched = max(workers_launched, int(n.get("Workers Launched", 0) or 0))
        for ch in n.get("Plans", []) or []:
            walk(ch)

    walk(plan)
    return {
        "plan_sha256": plan_hash(plan),
        "structure_sha": struct_sha,
        "device_sha": dev_sha,
        "gpu_nodes": gpu_nodes,
        "gpu_providers": providers,
        "workers_planned": workers_planned,
        "workers_launched": workers_launched,
        "total_cost": round(float(plan.get("Total Cost", 0.0)), 4),
        "startup_cost": round(float(plan.get("Startup Cost", 0.0)), 4),
    }


def classify_change(base_sig: dict[str, Any], cand_sig: dict[str, Any]) -> str:
    if base_sig["plan_sha256"] == cand_sig["plan_sha256"]:
        return "same_plan"
    if base_sig["structure_sha"] == cand_sig["structure_sha"]:
        if base_sig["device_sha"] == cand_sig["device_sha"]:
            if base_sig["workers_planned"] != cand_sig["workers_planned"]:
                return "parallel_only"
            return "same_plan"
        return "device_only"
    return "structure_and_device"


def geomean(xs: list[float]) -> float | None:
    vals = [x for x in xs if x > 0 and math.isfinite(x)]
    if not vals:
        return None
    return math.exp(sum(math.log(x) for x in vals) / len(vals))


def load_stage7_queries() -> list[dict[str, Any]]:
    ev = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))["splits"]
    qid_to_split = {f"{b}:{q}": sp for b, m in splits.items() for q, sp in m.items()}

    cpu_ref = {}
    with CPU_REF_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                cpu_ref[f"{r['query']['bench']}:{r['query']['id']}"] = r

    forced_set = set(ev["cohorts"]["stage9_stage11_forced_injection"])
    out = []
    for qkey in ev["cohorts"]["stage7_native_cost_competition"]:
        bench, qid = qkey.split(":")
        sp = qid_to_split[qkey]
        assert sp in ("dev", "val"), f"unexpected split {sp} for {qkey}"
        sql_path = query_sql_path(bench, qid)
        sql = sql_path.read_text(encoding="utf-8").strip().rstrip(";")
        out.append(
            {
                "query_id": qkey,
                "bench": bench,
                "qid": qid,
                "split": sp,
                "in_stage9_forced": qkey in forced_set,
                "sql_path": str(sql_path.relative_to(ROOT)),
                "sql": sql,
                "cpu_ref_ms": float(cpu_ref[qkey]["timing"]["execution_ms"]),
                "cpu_ref_digest": cpu_ref[qkey]["result"],
            }
        )
    return out


def run_query_arms(
    env,
    qinfo: dict[str, Any],
    arms: list[str],
    *,
    reps: int,
    timeout_s: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    db = qinfo["bench"]
    sql = qinfo["sql"]

    # 1. Warmup buffers once (short timeout, ignore timeout if slow)
    run_psql(
        env,
        db,
        arm_prelude("model_0", timeout_s=min(timeout_s, 15)) + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
        timeout_s=min(timeout_s, 15) + 10,
    )

    # 2. EXPLAIN (VERBOSE) + audit pass for every arm (clean, untimed)
    arm_data: dict[str, dict[str, Any]] = {}
    for arm in arms:
        need_audit = arm.startswith("model_")
        prelude = arm_prelude(arm, timeout_s=timeout_s, audit=need_audit)
        res = run_psql(env, db, prelude + [f"EXPLAIN (FORMAT JSON, VERBOSE) {sql}"], timeout_s=timeout_s + 15)
        if res.rc != 0:
            arm_data[arm] = {
                "query_id": qinfo["query_id"],
                "bench": qinfo["bench"],
                "split": qinfo["split"],
                "arm": arm,
                "status": "explain_error",
                "error": res.err.strip()[:300],
            }
            continue
        doc = json.loads(res.out)[0]
        plan = doc["Plan"]
        sig = extract_signatures(plan)
        audit_summary = None
        if need_audit:
            audit_summary = check_projection_and_tracker(parse_audit(res.err))
        arm_data[arm] = {
            "query_id": qinfo["query_id"],
            "bench": qinfo["bench"],
            "split": qinfo["split"],
            "arm": arm,
            "status": "pending",
            "explain_plan": plan,
            "explain_sig": sig,
            "audit": audit_summary,
            "all_execution_ms": [],
            "all_planning_ms": [],
            "workers_launched_list": [],
            "fallback_warnings": 0,
            "digest_match": None,
            "observed_digest": None,
            "error": None,
        }

    # 3. Interleaved timed EXPLAIN (ANALYZE) repetitions across arms
    rng = random.Random(seed)
    timed_out_or_failed: set[str] = set()
    for rep in range(reps):
        order = list(arms)
        rng.shuffle(order)
        for arm in order:
            rec = arm_data[arm]
            if rec["status"] == "explain_error" or arm in timed_out_or_failed:
                continue
            prelude = arm_prelude(arm, timeout_s=timeout_s, audit=False)
            res = run_psql(
                env,
                db,
                prelude + [f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"],
                timeout_s=timeout_s + 15,
            )
            if "GGQO cost_adapter fallback" in res.err:
                rec["fallback_warnings"] += 1
            if res.rc != 0:
                err_txt = res.err.strip()
                if "statement timeout" in err_txt.lower() or "timeout" in err_txt.lower():
                    rec["status"] = "timeout_30s"
                    rec["execution_ms"] = float(timeout_s * 1000.0)
                else:
                    rec["status"] = "exec_error"
                    rec["execution_ms"] = None
                rec["error"] = err_txt[:300]
                timed_out_or_failed.add(arm)
                continue
            doc = json.loads(res.out)[0]
            exec_ms = float(doc["Execution Time"])
            plan_ms = float(doc["Planning Time"])
            sig_act = extract_signatures(doc["Plan"])
            rec["all_execution_ms"].append(round(exec_ms, 3))
            rec["all_planning_ms"].append(round(plan_ms, 3))
            rec["workers_launched_list"].append(sig_act["workers_launched"])
            rec["actual_sig"] = sig_act

    # 4. Finalize metrics & verify result digest on non-failed arms
    ref_dig = qinfo["cpu_ref_digest"]
    for arm in arms:
        rec = arm_data[arm]
        if rec["status"] in ("explain_error", "timeout_30s", "exec_error"):
            continue
        rec["execution_ms"] = round(statistics.median(rec["all_execution_ms"]), 3)
        rec["planning_ms"] = round(statistics.median(rec["all_planning_ms"]), 3)
        rec["workers_planned"] = rec["actual_sig"]["workers_planned"]
        rec["workers_launched"] = int(statistics.median(rec["workers_launched_list"]))
        # Verify result digest against cpu-reference
        prelude = arm_prelude(arm, timeout_s=timeout_s, audit=False)
        n_rows, d_hash, dig_res = result_digest(env, db, sql, prelude)
        if dig_res.rc == 0:
            rec["observed_digest"] = {"n": n_rows, "hash": d_hash}
            rec["digest_match"] = (n_rows == ref_dig["n"] and d_hash == ref_dig["hash"])
            rec["status"] = "ok" if rec["digest_match"] else "digest_mismatch"
        else:
            rec["digest_match"] = False
            rec["status"] = "digest_error"
            rec["error"] = dig_res.err.strip()[:300]
    return arm_data


def summarize_results(records: list[dict[str, Any]], queries: list[dict[str, Any]]) -> dict[str, Any]:
    by_q_arm = {(r["query_id"], r["arm"]): r for r in records}
    q_meta = {q["query_id"]: q for q in queries}

    def slice_summary(qids: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = {"n_queries": len(qids), "arms": {}, "comparisons": {}}
        for arm in ARM_NAMES:
            recs = [by_q_arm[(q, arm)] for q in qids if (q, arm) in by_q_arm]
            ok = [r for r in recs if r["status"] == "ok"]
            to = [r for r in recs if r["status"] == "timeout_30s"]
            err = [r for r in recs if r["status"] not in ("ok", "timeout_30s")]
            # Capped execution ms (30000 ms for timeout)
            ms_ok = [r["execution_ms"] for r in ok]
            ms_capped = [r["execution_ms"] for r in ok] + [30000.0 for _ in to]
            audit_cands = sum((r["audit"]["candidate_count"] if r.get("audit") else 0) for r in recs)
            audit_fb = sum(
                (r["audit"]["status_counts"].get("fallback", 0) if r.get("audit") else 0)
                for r in recs
            )
            q_with_fb = sum(
                1
                for r in recs
                if (r.get("audit") and r["audit"]["status_counts"].get("fallback", 0) > 0)
                or r.get("fallback_warnings", 0) > 0
            )
            proj_ok = all((r["audit"]["all_projections_equal"] if r.get("audit") else True) for r in recs)
            trk_ok = all(
                (r["audit"]["lookup_revisions_match_registered_winner"] if r.get("audit") else True)
                for r in recs
            )
            out["arms"][arm] = {
                "ok": len(ok),
                "timeout_30s": len(to),
                "other_error": len(err),
                "digest_matches": sum(1 for r in recs if r.get("digest_match") is True),
                "total_ms_ok": round(sum(ms_ok), 2),
                "median_ms_ok": round(statistics.median(ms_ok), 2) if ms_ok else None,
                "geomean_ms_ok": round(geomean(ms_ok), 2) if ms_ok else None,
                "total_ms_capped": round(sum(ms_capped), 2),
                "geomean_ms_capped": round(geomean(ms_capped), 2) if ms_capped else None,
                "gpu_used_queries": sum(1 for r in ok if r["actual_sig"]["gpu_nodes"] > 0),
                "parallel_launched_queries": sum(1 for r in ok if r["workers_launched"] > 0),
                "audit_candidates": audit_cands,
                "audit_fallbacks": audit_fb,
                "queries_with_fallback": q_with_fb,
                "fallback_query_rate": round(q_with_fb / len(recs), 4) if recs else 0.0,
                "all_projections_equal": proj_ok,
                "lookup_revisions_match_registered_winner": trk_ok,
                "timeout_queries": [r["query_id"] for r in to],
                "error_queries": [{"query_id": r["query_id"], "status": r["status"], "error": r.get("error")} for r in err],
            }

        # Pairwise comparisons: model_0 vs native_default_0, model_0 vs prefer_gpu_0, model_2 vs native_default_2, model_0 vs cpu_0
        pairs = [
            ("model_0_vs_native_default_0", "native_default_0", "model_0"),
            ("model_0_vs_prefer_gpu_0", "prefer_gpu_0", "model_0"),
            ("model_2_vs_native_default_2", "native_default_2", "model_2"),
            ("model_2_vs_model_0", "model_0", "model_2"),
            ("model_2_par_vs_model_0", "model_0", "model_2_par"),
            ("model_2_par_vs_native_default_2", "native_default_2", "model_2_par"),
        ]
        for label, base_arm, cand_arm in pairs:
            ratios_both_ok = []
            ratios_capped = []
            buckets: dict[str, list[dict[str, Any]]] = {
                "same_plan": [],
                "device_only": [],
                "parallel_only": [],
                "structure_and_device": [],
            }
            wins = losses = ties = 0
            for q in qids:
                rb = by_q_arm.get((q, base_arm))
                rc = by_q_arm.get((q, cand_arm))
                if not rb or not rc:
                    continue
                if "explain_sig" not in rb or "explain_sig" not in rc:
                    continue
                b_ms = rb.get("execution_ms")
                c_ms = rc.get("execution_ms")
                if b_ms is None or c_ms is None:
                    continue
                ratio = b_ms / max(c_ms, 1e-6)  # >1 means candidate faster
                ratios_capped.append(ratio)
                if rb["status"] == "ok" and rc["status"] == "ok":
                    ratios_both_ok.append(ratio)
                if ratio >= 1.05:
                    wins += 1
                elif ratio <= 1.0 / 1.05:
                    losses += 1
                else:
                    ties += 1
                cls = classify_change(rb["explain_sig"], rc["explain_sig"])
                buckets[cls].append(
                    {
                        "query_id": q,
                        "base_ms": b_ms,
                        "cand_ms": c_ms,
                        "base_status": rb["status"],
                        "cand_status": rc["status"],
                        "speedup": round(ratio, 4),
                    }
                )
            bucket_stats = {}
            for bname, items in buckets.items():
                sp = [it["speedup"] for it in items]
                ok_sp = [it["speedup"] for it in items if it["base_status"] == "ok" and it["cand_status"] == "ok"]
                bucket_stats[bname] = {
                    "count": len(items),
                    "geomean_speedup_capped": round(geomean(sp), 4) if sp else None,
                    "geomean_speedup_both_ok": round(geomean(ok_sp), 4) if ok_sp else None,
                    "base_total_ms_capped": round(sum(it["base_ms"] for it in items), 2),
                    "cand_total_ms_capped": round(sum(it["cand_ms"] for it in items), 2),
                    "queries": items,
                }
            out["comparisons"][label] = {
                "n_pairs_capped": len(ratios_capped),
                "n_pairs_both_ok": len(ratios_both_ok),
                "geomean_speedup_capped": round(geomean(ratios_capped), 4) if ratios_capped else None,
                "geomean_speedup_both_ok": round(geomean(ratios_both_ok), 4) if ratios_both_ok else None,
                "wins_gt5pct": wins,
                "losses_gt5pct": losses,
                "ties_within5pct": ties,
                "by_change_type": bucket_stats,
            }

        # Also compare model_0 and model_2 against frozen cpu_ref_ms
        for arm in ARM_NAMES:
            sp_ok = []
            sp_cap = []
            for q in qids:
                r = by_q_arm.get((q, arm))
                if not r or r.get("execution_ms") is None:
                    continue
                ratio = q_meta[q]["cpu_ref_ms"] / max(r["execution_ms"], 1e-6)
                sp_cap.append(ratio)
                if r["status"] == "ok":
                    sp_ok.append(ratio)
            out["arms"][arm]["geomean_speedup_vs_cpu0_ok"] = round(geomean(sp_ok), 4) if sp_ok else None
            out["arms"][arm]["geomean_speedup_vs_cpu0_capped"] = round(geomean(sp_cap), 4) if sp_cap else None
        return out

    all_qids = [q["query_id"] for q in queries]
    dev_qids = [q["query_id"] for q in queries if q["split"] == "dev"]
    val_qids = [q["query_id"] for q in queries if q["split"] == "val"]
    return {
        "schema": "ggqo.stage7.native-competition.v1",
        "overall": slice_summary(all_qids),
        "dev": slice_summary(dev_qids),
        "val": slice_summary(val_qids),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--timeout-s", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0, help="If >0, run only first N queries for smoke test")
    ap.add_argument("--queries", nargs="*", default=None, help="Optional explicit query_ids to run")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "records.jsonl"
    plans_path = out_dir / "explain_plans.jsonl"

    env = load_env(ROOT / "configs" / "local.yaml")
    queries = load_stage7_queries()
    if args.queries:
        want = set(args.queries)
        queries = [q for q in queries if q["query_id"] in want]
    elif args.limit > 0:
        queries = queries[: args.limit]

    all_records: list[dict[str, Any]] = []
    t0 = time.time()
    for idx, qinfo in enumerate(queries):
        q_start = time.time()
        arm_map = run_query_arms(
            env,
            qinfo,
            ARM_NAMES,
            reps=args.reps,
            timeout_s=args.timeout_s,
            seed=20261201 + idx,
        )
        parts = []
        for arm in ARM_NAMES:
            rec = arm_map[arm]
            plan_obj = rec.pop("explain_plan", None)
            if plan_obj is not None:
                with plans_path.open("a", encoding="utf-8") as pf:
                    pf.write(
                        json.dumps(
                            {
                                "query_id": rec["query_id"],
                                "bench": rec["bench"],
                                "split": rec["split"],
                                "arm": arm,
                                "plan": plan_obj,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            all_records.append(rec)
            with records_path.open("a", encoding="utf-8") as rf:
                rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ms_s = f"{rec.get('execution_ms'):.1f}" if rec.get("execution_ms") is not None else "ERR"
            st_s = "" if rec["status"] == "ok" else f"[{rec['status']}]"
            parts.append(f"{arm}={ms_s}{st_s}")
        elapsed = time.time() - q_start
        print(
            f"[{idx+1:2d}/{len(queries)}] {qinfo['query_id']:9s} ({qinfo['split']}) "
            f"cpu0={qinfo['cpu_ref_ms']:.1f} | " + " ".join(parts) + f" ({elapsed:.1f}s)",
            flush=True,
        )

    summary = summarize_results(all_records, queries)
    summary["elapsed_wall_s"] = round(time.time() - t0, 2)
    summary["reps"] = args.reps
    summary["timeout_s"] = args.timeout_s
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("\n=== SUMMARY ===")
    for sp in ("overall", "dev", "val"):
        s = summary[sp]
        if s["n_queries"] == 0:
            continue
        print(f"\n[{sp.upper()}] n={s['n_queries']}")
        for arm in ARM_NAMES:
            a = s["arms"][arm]
            print(
                f"  {arm:18s}: ok={a['ok']:2d} to={a['timeout_30s']:2d} err={a['other_error']} "
                f"dig={a['digest_matches']:2d} tot_cap={a['total_ms_capped']:9.1f}ms "
                f"gm_cap={a['geomean_ms_capped']} vs_cpu0={a['geomean_speedup_vs_cpu0_capped']} "
                f"gpu_q={a['gpu_used_queries']:2d} par_q={a['parallel_launched_queries']:2d} "
                f"fb_rate={a['fallback_query_rate']}"
            )
        for cname, c in s["comparisons"].items():
            bstr = ", ".join(
                f"{bk}:{bv['count']}({bv['geomean_speedup_capped']}x)"
                for bk, bv in c["by_change_type"].items()
            )
            print(
                f"  {cname:28s}: gm_cap={c['geomean_speedup_capped']}x gm_ok={c['geomean_speedup_both_ok']}x "
                f"W/L/T={c['wins_gt5pct']}/{c['losses_gt5pct']}/{c['ties_within5pct']} | {bstr}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
