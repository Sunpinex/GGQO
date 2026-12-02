#!/usr/bin/env python3
"""阶段 9.6 主评测：29 条锁定强制注入查询（19 dev + 10 val，零接触 43 test）全链路实机对照。

交错 3 轮实测 4 组强制注入臂，并按阶段 7 冻结灰盒并行度规则（theta*=0.00）派生并行决策臂：
  - strong_decoupled_w0 : 强解耦主对照（固定纯 CPU 树结构，仅优设备+融合，w=0）
  - strong_decoupled_w2 : 强解耦主对照（w=2）
  - joint_w0            : 阶段 9 全联合梯度搜索 + 局部精化 + 预检/回退（w=0）
  - joint_w2            : 阶段 9 全联合梯度搜索 + 局部精化 + 预检/回退（w=2）
  - joint_par / strong_decoupled_par : 按阶段 7 冻结灰盒规则在 w∈{0,2} 间择优（不混算联合搜索净增量）

同时自动并列汇报与阶段 8 同估计器原生规划器（model_0_estcard / model_2_estcard）
及阶段 7 冻结原生 PG-Strom（native_default_0 / native_default_2 / prefer_gpu_0）的配对对比。
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.costmodel import load_catalog_stats  # noqa: E402
from ggqo.representation import build_query_graph_from_file, encode_explain_plan  # noqa: E402
from ggqo.search import (  # noqa: E402
    JointPlanSearcher,
    PlanInjector,
    SearchConfig,
    StrongDecoupledSearcher,
    load_stage9_models,
)

EVAL_PATH = ROOT / "configs" / "stage5_evaluation.json"
CAP_MASK_PATH = ROOT / "results" / "stage5" / "frozen" / "capability-mask.json"
CATALOG_PATH = ROOT / "configs" / "catalog_stats.json"
HW_PATH = ROOT / "configs" / "hardware_config.json"
RESIDUAL_PATH = ROOT / "configs" / "stage6_residual.pt"
CARD_PATH = ROOT / "configs" / "stage8_cardinality.pt"
BASE_SCANS_PATH = ROOT / "configs" / "stage8_base_scans.json"
CPU_REF_PATH = ROOT / "results" / "stage5" / "frozen" / "cpu-reference.jsonl"

STAGE8_RECORDS_DEFAULT = ROOT / "results_local" / "stage8" / "native-card-control-v2-20261201-2055" / "records.jsonl"
STAGE7_RECORDS_DEFAULT = ROOT / "results_local" / "stage7" / "native-competition-20261201-1635" / "records.jsonl"

ARMS = ("strong_decoupled_w0", "strong_decoupled_w2", "joint_w0", "joint_w2")


def geomean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v is not None and v > 0]
    if not pos:
        return None
    return float(math.exp(sum(math.log(v) for v in pos) / len(pos)))


def _load_cpu_refs() -> tuple[dict[str, dict], dict[str, tuple[int, int]], dict[str, float]]:
    plans: dict[str, dict] = {}
    digests: dict[str, tuple[int, int]] = {}
    exec_ms: dict[str, float] = {}
    for line in CPU_REF_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        qk = f"{r['query']['bench']}:{int(r['query']['id'])}"
        plans[qk] = r["actual"]["plan"]
        digests[qk] = (int(r["result"]["n"]), int(r["result"]["hash"]))
        exec_ms[qk] = float(r["timing"]["execution_ms"])
    return plans, digests, exec_ms


def _load_external_stage_records(path: Path) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        qk = r.get("query_id")
        arm = r.get("arm")
        if not qk or not arm:
            continue
        if r.get("status") == "ok" and r.get("digest_match", True):
            ms = r.get("median_exec_ms")
            if ms is None:
                ms = r.get("execution_ms")
            if ms is None:
                ms = r.get("median_ms")
            if ms is not None and float(ms) > 0:
                out[(qk, arm)] = float(ms)
    return out


def _compare_pair(
    qids: list[str],
    base_ms_map: dict[str, float],
    cand_ms_map: dict[str, float],
) -> dict[str, Any]:
    paired = [q for q in qids if q in base_ms_map and q in cand_ms_map]
    if not paired:
        return {"n_paired": 0}
    b_vals = [base_ms_map[q] for q in paired]
    c_vals = [cand_ms_map[q] for q in paired]
    gb = geomean(b_vals)
    gc = geomean(c_vals)
    ratios = [base_ms_map[q] / cand_ms_map[q] for q in paired]
    wins = sum(1 for r in ratios if r > 1.05)
    losses = sum(1 for r in ratios if r < (1.0 / 1.05))
    ties = len(paired) - wins - losses
    return {
        "n_paired": len(paired),
        "base_geomean_ms": round(gb, 3) if gb else None,
        "cand_geomean_ms": round(gc, 3) if gc else None,
        "geomean_speedup": round(gb / gc, 4) if (gb and gc) else None,
        "base_total_ms": round(sum(b_vals), 2),
        "cand_total_ms": round(sum(c_vals), 2),
        "total_speedup": round(sum(b_vals) / max(sum(c_vals), 1e-6), 4),
        "median_speedup": round(statistics.median(ratios), 4),
        "wins_gt5pct": wins,
        "losses_gt5pct": losses,
        "ties_within5pct": ties,
    }


def _summarize_split(
    qids: list[str],
    records: dict[tuple[str, str], dict[str, Any]],
    par_records: dict[tuple[str, str], dict[str, Any]],
    s8_map: dict[tuple[str, str], float],
    s7_map: dict[tuple[str, str], float],
    cpu_ms_map: dict[str, float],
) -> dict[str, Any]:
    arms_summary: dict[str, Any] = {}
    arm_exec_maps: dict[str, dict[str, float]] = {}

    for arm in ARMS:
        ok_qs = [
            q for q in qids
            if records[(q, arm)]["status"] == "ok" and records[(q, arm)]["digest_match"]
        ]
        ms_map = {q: records[(q, arm)]["median_exec_ms"] for q in ok_qs}
        arm_exec_maps[arm] = ms_map
        all_recs = [records[(q, arm)] for q in qids]
        ok_recs = [records[(q, arm)] for q in ok_qs]
        arms_summary[arm] = {
            "total_queries": len(qids),
            "executable_digest_ok": len(ok_qs),
            "planned_match_count": sum(1 for r in all_recs if r["preflight_ok"]),
            "actual_match_count": sum(1 for r in ok_recs if r["placement_match"]),
            "actual_match_or_short_circuit_count": sum(1 for r in ok_recs if r["placement_match"] or r["short_circuit_only"]),
            "fallback_count": sum(1 for r in all_recs if r["fallback_used"]),
            "fallback_rate": round(sum(1 for r in all_recs if r["fallback_used"]) / max(1, len(all_recs)), 4),
            "gpu_used_count": sum(1 for r in ok_recs if r["gpu_used"]),
            "geomean_exec_ms": round(geomean(list(ms_map.values())), 3) if ms_map else None,
            "total_exec_ms": round(sum(ms_map.values()), 2),
            "median_exec_ms": round(statistics.median(ms_map.values()), 3) if ms_map else None,
            "median_search_ms": round(statistics.median([r["search_ms"] for r in all_recs]), 2),
            "total_search_ms": round(sum(r["search_ms"] for r in all_recs), 2),
            "median_preflight_ms": round(statistics.median([r["preflight_ms"] for r in all_recs]), 2),
            "median_planning_ms": round(statistics.median([r["median_planning_ms"] for r in ok_recs]), 3) if ok_recs else None,
            "median_relaxation_gap": round(statistics.median([r["relaxation_gap"] for r in all_recs]), 4),
            "median_refine_gain_pct": round(statistics.median([r["local_refine_gain_pct"] for r in all_recs]), 2),
            "error_queries": [q for q in qids if q not in ok_qs],
        }

    for parm in ("strong_decoupled_par", "joint_par"):
        ok_qs = [
            q for q in qids
            if par_records[(q, parm)]["status"] == "ok" and par_records[(q, parm)]["digest_match"]
        ]
        ms_map = {q: par_records[(q, parm)]["median_exec_ms"] for q in ok_qs}
        arm_exec_maps[parm] = ms_map
        chosen_w2 = sum(1 for q in qids if par_records[(q, parm)]["chosen_workers"] == 2)
        arms_summary[parm] = {
            "total_queries": len(qids),
            "executable_digest_ok": len(ok_qs),
            "chosen_w2_count": chosen_w2,
            "geomean_exec_ms": round(geomean(list(ms_map.values())), 3) if ms_map else None,
            "total_exec_ms": round(sum(ms_map.values()), 2),
            "median_exec_ms": round(statistics.median(ms_map.values()), 3) if ms_map else None,
        }

    s8_m0 = {q: s8_map[(q, "model_0_estcard")] for q in qids if (q, "model_0_estcard") in s8_map}
    s8_m2 = {q: s8_map[(q, "model_2_estcard")] for q in qids if (q, "model_2_estcard") in s8_map}
    s7_n0 = {q: s7_map[(q, "native_default_0")] for q in qids if (q, "native_default_0") in s7_map}
    s7_n2 = {q: s7_map[(q, "native_default_2")] for q in qids if (q, "native_default_2") in s7_map}
    s7_pg0 = {q: s7_map[(q, "prefer_gpu_0")] for q in qids if (q, "prefer_gpu_0") in s7_map}
    cpu0 = {q: cpu_ms_map[q] for q in qids if q in cpu_ms_map}

    comparisons = {
        "joint_w0_vs_strong_decoupled_w0": _compare_pair(qids, arm_exec_maps["strong_decoupled_w0"], arm_exec_maps["joint_w0"]),
        "joint_w2_vs_strong_decoupled_w2": _compare_pair(qids, arm_exec_maps["strong_decoupled_w2"], arm_exec_maps["joint_w2"]),
        "joint_par_vs_strong_decoupled_par": _compare_pair(qids, arm_exec_maps["strong_decoupled_par"], arm_exec_maps["joint_par"]),
        "joint_w0_vs_stage8_model_0_estcard": _compare_pair(qids, s8_m0, arm_exec_maps["joint_w0"]),
        "joint_w2_vs_stage8_model_2_estcard": _compare_pair(qids, s8_m2, arm_exec_maps["joint_w2"]),
        "joint_w0_vs_stage7_native_default_0": _compare_pair(qids, s7_n0, arm_exec_maps["joint_w0"]),
        "joint_w0_vs_stage7_prefer_gpu_0": _compare_pair(qids, s7_pg0, arm_exec_maps["joint_w0"]),
        "joint_w2_vs_stage7_native_default_2": _compare_pair(qids, s7_n2, arm_exec_maps["joint_w2"]),
        "joint_par_vs_stage7_native_default_2": _compare_pair(qids, s7_n2, arm_exec_maps["joint_par"]),
        "joint_par_vs_stage7_prefer_gpu_0": _compare_pair(qids, s7_pg0, arm_exec_maps["joint_par"]),
        "joint_w0_vs_cpu_ref": _compare_pair(qids, cpu0, arm_exec_maps["joint_w0"]),
        "joint_par_vs_cpu_ref": _compare_pair(qids, cpu0, arm_exec_maps["joint_par"]),
    }
    return {"arms": arms_summary, "comparisons": comparisons}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output directory under results_local/stage9/")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--timeout-s", type=int, default=30)
    ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--steps", type=int, default=35)
    ap.add_argument("--refine-steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume-from", type=str, default=None)
    args = ap.parse_args()

    torch.set_num_threads(1)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = load_env(ROOT / "configs" / "local.yaml")
    ev = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    cap = json.loads(CAP_MASK_PATH.read_text(encoding="utf-8"))
    cat = load_catalog_stats(CATALOG_PATH)
    bscan = json.loads(BASE_SCANS_PATH.read_text(encoding="utf-8"))["queries"]
    cpu_plans, cpu_digests, cpu_ms_map = _load_cpu_refs()
    s8_map = _load_external_stage_records(STAGE8_RECORDS_DEFAULT)
    s7_map = _load_external_stage_records(STAGE7_RECORDS_DEFAULT)

    cm, est, _ = load_stage9_models(HW_PATH, RESIDUAL_PATH, CARD_PATH, use_residual=True)
    injector = PlanInjector(env, HW_PATH, timeout_s=args.timeout_s)

    q29 = ev["cohorts"]["stage9_stage11_forced_injection"]

    resumed_recs: dict[tuple[str, str], dict[str, Any]] = {}
    resumed_plans: dict[tuple[str, str], dict[str, Any]] = {}
    if args.resume_from:
        rdir = Path(args.resume_from)
        if (rdir / "records.jsonl").exists():
            for line in (rdir / "records.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    resumed_recs[(rec["query_id"], rec["arm"])] = rec
        if (rdir / "explain_plans.jsonl").exists():
            for line in (rdir / "explain_plans.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    resumed_plans[(rec["query_id"], rec["arm"])] = rec
        print(f"Resumed {len(resumed_recs)} records from {rdir}")

    rng = random.Random(args.seed)
    records: dict[tuple[str, str], dict[str, Any]] = {}
    rec_path = out_dir / "records.jsonl"
    plans_path = out_dir / "explain_plans.jsonl"

    with rec_path.open("w", encoding="utf-8") as rf, plans_path.open("w", encoding="utf-8") as pf:
        for idx, qk in enumerate(q29, 1):
            info = ev["queries"][qk]
            bench, qid = qk.split(":")
            split = info["split"]

            if all((qk, a) in resumed_recs and (qk, a) in resumed_plans for a in ARMS):
                for a in ARMS:
                    records[(qk, a)] = resumed_recs[(qk, a)]
                    rf.write(json.dumps(records[(qk, a)], ensure_ascii=False) + "\n")
                    pf.write(json.dumps(resumed_plans[(qk, a)], ensure_ascii=False) + "\n")
                rf.flush()
                pf.flush()
                r0, r2 = records[(qk, "joint_w0")], records[(qk, "joint_w2")]
                print(f"[{idx:2d}/{len(q29)}] {qk:10s} [{split}] RESUMED | j0={r0.get('median_exec_ms')} j2={r2.get('median_exec_ms')}")
                continue

            sql = (ROOT / info["sql"]).read_text(encoding="utf-8").strip().rstrip(";")
            sc = bscan[qk]
            g = build_query_graph_from_file(
                ROOT / info["sql"],
                bench=bench,
                query_id=qid,
                catalog_stats=cat,
                scan_rows={a: v["plan_rows"] for a, v in sc.items()},
                scan_widths={a: v["width"] for a, v in sc.items()},
                capability_mask=cap,
            )
            with torch.no_grad():
                card_cache = est.predict_all_connected_subsets(g)
            card_str = ";".join(f"{','.join(k)}={v:.2f}" for k, v in sorted(card_cache.items()))
            cpu_dp = encode_explain_plan(g, cpu_plans[qk])

            # 1. 搜索 + 预检（4 臂均先完成规划，再做 3 轮交错实机计时避免缓存偏向）
            search_outs: dict[str, Any] = {}
            preflights: dict[str, dict[str, Any]] = {}
            for arm in ARMS:
                w = 2 if arm.endswith("_w2") else 0
                base_cfg = SearchConfig(
                    restarts=args.restarts,
                    steps_per_restart=args.steps,
                    local_refine_max_steps=args.refine_steps,
                    workers=w,
                    seed=args.seed,
                )
                if arm.startswith("strong_decoupled"):
                    s_out = StrongDecoupledSearcher(cm, est, base_cfg).search(
                        g, cpu_dp, workers=w, card_cache=card_cache,
                    )
                else:
                    s_out = JointPlanSearcher(cm, est, base_cfg).search(
                        g, config=base_cfg, card_cache=card_cache,
                    )
                search_outs[arm] = s_out
                preflights[arm] = injector.preflight_candidates(bench, sql, s_out.candidates)

            # 2. 交错 3 轮执行
            arm_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS}
            for rep in range(args.reps):
                order = list(ARMS)
                rng.shuffle(order)
                for arm in order:
                    w = 2 if arm.endswith("_w2") else 0
                    ex = injector.execute_once(
                        bench,
                        sql,
                        preflights[arm],
                        fallback_workers=w,
                        fallback_card_str=card_str,
                        allow_fallback=True,
                    )
                    arm_runs[arm].append(ex)

            # 3. 每臂结果摘要核对并落盘
            ref_dig = cpu_digests.get(qk)
            for arm in ARMS:
                s_out = search_outs[arm]
                pf_res = preflights[arm]
                runs = arm_runs[arm]
                ok_runs = [r for r in runs if r["status"] == "ok"]
                if len(ok_runs) == args.reps:
                    exec_list = [r["execution_ms"] for r in ok_runs]
                    plan_list = [r["planning_ms"] for r in ok_runs]
                    med_exec = float(statistics.median(exec_list))
                    med_plan = float(statistics.median(plan_list))
                    # 选最接近中位数的一轮记录 plan 详情与摘要校验
                    rep_best = min(ok_runs, key=lambda r: abs(r["execution_ms"] - med_exec))
                    dig = injector.verify_digest(bench, sql, rep_best["gucs_used"], ref_dig)
                    status = "ok"
                    err_str = None
                    fb_used = any(r["fallback_used"] for r in ok_runs)
                    fb_reason = next((r["fallback_reason"] for r in ok_runs if r["fallback_used"]), None)
                    placement_match = all(r["placement_match"] for r in ok_runs)
                    short_circuit_only = (not placement_match) and all(
                        r["placement_match"] or r.get("short_circuit_only", False) for r in ok_runs
                    )
                    gpu_used = bool(rep_best["gpu_used"])
                    gpu_nodes = int(rep_best.get("gpu_nodes", 0))
                    workers_launched = int(rep_best.get("workers_launched", 0))
                    plan_sha = rep_best["plan_sha256"]
                    explain_doc = rep_best["explain_doc"]
                else:
                    exec_list = [r.get("execution_ms") for r in runs]
                    plan_list = [r.get("planning_ms") for r in runs]
                    med_exec = None
                    med_plan = None
                    dig = {"n": None, "hash": None, "digest_match": False}
                    status = "error"
                    err_str = next((r.get("error") for r in runs if r["status"] != "ok"), "error")
                    fb_used = any(r.get("fallback_used", False) for r in runs)
                    fb_reason = next((r.get("fallback_reason") for r in runs if r.get("fallback_reason")), err_str)
                    placement_match = False
                    short_circuit_only = False
                    gpu_used = False
                    gpu_nodes = 0
                    workers_launched = 0
                    plan_sha = None
                    explain_doc = None

                rec = {
                    "query_id": qk,
                    "bench": bench,
                    "split": split,
                    "arm": arm,
                    "workers_target": 2 if arm.endswith("_w2") else 0,
                    "status": status,
                    "error": err_str,
                    "digest_match": dig["digest_match"],
                    "observed_digest": {"n": dig["n"], "hash": dig["hash"]},
                    "exec_ms_runs": exec_list,
                    "median_exec_ms": round(med_exec, 3) if med_exec is not None else None,
                    "median_planning_ms": round(med_plan, 3) if med_plan is not None else None,
                    "search_ms": s_out.search_ms,
                    "gradient_ms": s_out.gradient_ms,
                    "local_refine_ms": s_out.local_refine_ms,
                    "preflight_ms": pf_res["preflight_ms"],
                    "preflight_ok": pf_res["ok"],
                    "preflight_attempts": len(pf_res["attempts"]),
                    "model_best_ms": round(s_out.best.total_ms, 3),
                    "model_white_ms": round(s_out.best.white_ms, 3),
                    "model_residual_delta": round(s_out.best.residual_delta, 4),
                    "peak_vram_mib": round(s_out.best.peak_vram_mib, 2),
                    "relaxation_gap": s_out.relaxation_gap,
                    "local_refine_gain_pct": s_out.local_refine_gain_pct,
                    "candidates_evaluated": s_out.candidates_evaluated,
                    "rejected_memory": s_out.rejected_memory,
                    "placement_match": placement_match,
                    "short_circuit_only": short_circuit_only,
                    "fallback_used": fb_used,
                    "fallback_reason": fb_reason,
                    "gpu_used": gpu_used,
                    "gpu_nodes": gpu_nodes,
                    "workers_launched": workers_launched,
                    "plan_sha256": plan_sha,
                    "device_map": pf_res["device_map"],
                }
                records[(qk, arm)] = rec
                rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                pf.write(json.dumps({"query_id": qk, "arm": arm, "plan": explain_doc}, ensure_ascii=False) + "\n")
            rf.flush()
            pf.flush()

            d0 = records[(qk, "strong_decoupled_w0")]
            d2 = records[(qk, "strong_decoupled_w2")]
            j0 = records[(qk, "joint_w0")]
            j2 = records[(qk, "joint_w2")]
            s8_0 = s8_map.get((qk, "model_0_estcard"))
            s8_2 = s8_map.get((qk, "model_2_estcard"))
            print(
                f"[{idx:2d}/{len(q29)}] {qk:10s} [{split}] "
                f"w0: dec={d0['median_exec_ms']} s8={s8_0} joint={j0['median_exec_ms']}(fb={int(j0['fallback_used'])},srch={j0['search_ms']:.0f}ms) | "
                f"w2: dec={d2['median_exec_ms']} s8={s8_2} joint={j2['median_exec_ms']}(fb={int(j2['fallback_used'])})"
            )

    # 4. 派生阶段 7 并行度规则臂（theta*=0.00，严格零重复计入联合搜索净增量）
    par_records: dict[tuple[str, str], dict[str, Any]] = {}
    for qk in q29:
        for prefix in ("strong_decoupled", "joint"):
            r0 = records[(qk, f"{prefix}_w0")]
            r2 = records[(qk, f"{prefix}_w2")]
            c0, c2 = r0["model_best_ms"], r2["model_best_ms"]
            chosen_w = 2 if ((c0 - c2) / max(c0, 1e-6) > 0.0) else 0
            chosen = r2 if chosen_w == 2 else r0
            par_records[(qk, f"{prefix}_par")] = {
                "query_id": qk,
                "chosen_workers": chosen_w,
                "status": chosen["status"],
                "digest_match": chosen["digest_match"],
                "median_exec_ms": chosen["median_exec_ms"],
                "model_w0_ms": c0,
                "model_w2_ms": c2,
            }

    # 5. 汇总：按 dev / val / all 与按基准（tpch / tpcds / job）
    summary: dict[str, Any] = {
        "schema": "ggqo.stage9.joint-eval.v1",
        "cohort": "stage9_stage11_forced_injection",
        "n_queries": len(q29),
        "reps": args.reps,
        "timeout_s": args.timeout_s,
        "search_budget": {
            "restarts": args.restarts,
            "steps_per_restart": args.steps,
            "local_refine_max_steps": args.refine_steps,
            "seed": args.seed,
            "stage7_parallel_theta": 0.0,
        },
        "splits": {},
        "by_bench": {},
    }
    for sp in ("dev", "val", "all"):
        qs = [q for q in q29 if sp == "all" or ev["queries"][q]["split"] == sp]
        summary["splits"][sp] = _summarize_split(qs, records, par_records, s8_map, s7_map, cpu_ms_map)
    for bench in ("tpch", "tpcds", "job"):
        qs = [q for q in q29 if q.startswith(bench + ":")]
        summary["by_bench"][bench] = _summarize_split(qs, records, par_records, s8_map, s7_map, cpu_ms_map)

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Stage 9 Joint Search Evaluation Summary (29 Locked Forced-Injection Queries) ===")
    for sp in ("dev", "val", "all"):
        s = summary["splits"][sp]
        print(f"\n--- SPLIT: {sp.upper()} ---")
        for arm in ARMS:
            a = s["arms"][arm]
            print(
                f"  {arm:20s}: ok={a['executable_digest_ok']}/{a['total_queries']} "
                f"pf={a['planned_match_count']}/{a['total_queries']} fb={a['fallback_count']} "
                f"geomean={a['geomean_exec_ms']}ms tot={a['total_exec_ms']}ms "
                f"med_srch={a['median_search_ms']}ms gap={a['median_relaxation_gap']:+.4f}"
            )
        for parm in ("strong_decoupled_par", "joint_par"):
            a = s["arms"][parm]
            print(
                f"  {parm:20s}: ok={a['executable_digest_ok']}/{a['total_queries']} "
                f"w2={a['chosen_w2_count']}/{a['total_queries']} "
                f"geomean={a['geomean_exec_ms']}ms tot={a['total_exec_ms']}ms"
            )
        print("  Key Paired Speedups:")
        for cname in (
            "joint_w0_vs_strong_decoupled_w0",
            "joint_w2_vs_strong_decoupled_w2",
            "joint_w0_vs_stage8_model_0_estcard",
            "joint_w2_vs_stage8_model_2_estcard",
            "joint_w0_vs_stage7_native_default_0",
            "joint_w2_vs_stage7_native_default_2",
            "joint_par_vs_stage7_native_default_2",
            "joint_par_vs_strong_decoupled_par",
        ):
            c = s["comparisons"][cname]
            if c.get("n_paired"):
                print(
                    f"    {cname:38s} (n={c['n_paired']:2d}): "
                    f"geomean {c['base_geomean_ms']}->{c['cand_geomean_ms']}ms (x{c['geomean_speedup']}) | "
                    f"tot {c['base_total_ms']}->{c['cand_total_ms']}ms (x{c['total_speedup']}) | "
                    f"W/L/T={c['wins_gt5pct']}/{c['losses_gt5pct']}/{c['ties_within5pct']}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
