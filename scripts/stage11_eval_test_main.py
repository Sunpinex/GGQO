#!/usr/bin/env python3
"""阶段 11 步骤 11.3–11.4：43 条正式盲测集（test）端到端四级归因主评测。

严格遵守《实验设计》§9.4–§9.6 与 §11.3 阶段 11 规则：
1. 严格冻结宿主、阶段 6 代价模型（configs/stage6_residual.pt）、阶段 7 原生适配与并行规则
   （theta*=0.00）、阶段 8 基数模型（configs/stage8_cardinality.pt）、阶段 9 联合搜索器与预算
   （restarts=4, steps_per_restart=35, local_refine_max_steps=30, seed=42）以及阶段 10 冻结
   方向保真模型（configs/stage10_direction_cardinality.pt）；
2. 分列两大执行轨道并完整汇报全集覆盖、排除、超时、回退与回退后延迟：
   - 轨道 A（全 43 条盲测集均可运行，原生代价竞争路径）：
       cpu_0, cpu_2, prefer_gpu_0（阶段 5 冻结调优原生）, native_default_2（最强原生并行）,
       model_0, model_2, model_par（阶段 7 可微代价模型，设备/结构维与并行度维严格分列）；
   - 轨道 B（全部通过预注册静态能力规则的 joint_injection_eligible 盲测子集）：
       model_0_estcard, model_2_estcard（阶段 8 同估计器原生规划器，分离更换估计器效应）,
       strong_decoupled_w0/w2/par（强解耦共同主对照：固定 CPU 树 + 相同阶段 6/8 模型）,
       joint_s8_w0/w2/par（第 3 级：阶段 9 联合搜索 + 阶段 8 估计器）,
       joint_s10_w0/w2/par（第 4 级：阶段 9 联合搜索 + 阶段 10 方向保真估计器）,
       joint_s10_qerr_w0/w2/par（阶段 10 同预算点误差对照，盲测直验训练目标差异）；
3. 每条查询全部适用臂在 R=3 轮内随机交错实机计时（直接目标计划中完全相同的 (w, device_map)
   同轮复用消除伪噪声），逐臂校验结果哈希与纯 CPU 参照一致，并输出配对 Wilcoxon 符号秩检验、
   Cliff's δ、中位相对下降与 §9.6 预注册成功判据核对。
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

import torch
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.costmodel import load_catalog_stats  # noqa: E402
from ggqo.db import result_digest, run_psql  # noqa: E402
from ggqo.estimator import DiffCardinalityEstimator  # noqa: E402
from ggqo.representation import (  # noqa: E402
    build_query_graph_from_file,
    encode_explain_plan,
)
from ggqo.search import (  # noqa: E402
    JointPlanSearcher,
    PlanInjector,
    SearchConfig,
    StrongDecoupledSearcher,
    load_stage9_models,
)
from ggqo.splits import assert_allowed, load_splits  # noqa: E402

SPLITS_PATH = ROOT / "configs" / "splits.json"
CAP_MASK_PATH = ROOT / "results" / "stage5" / "frozen" / "capability-mask.json"
CATALOG_PATH = ROOT / "configs" / "catalog_stats.json"
HW_PATH = ROOT / "configs" / "hardware_config.json"
RESIDUAL_PATH = ROOT / "configs" / "stage6_residual.pt"
CARD_S8_PATH = ROOT / "configs" / "stage8_cardinality.pt"
CARD_S10_DIR_PATH = ROOT / "configs" / "stage10_direction_cardinality.pt"
CARD_S10_QERR_DEFAULT = ROOT / "results_local" / "stage10" / "train-compare-20261202-2204" / "checkpoints" / "q_error_seed42.pt"
NATIVE_CFG_PATH = ROOT / "configs" / "stage5_native.json"

TRACK_A_ARMS = ("cpu_0", "cpu_2", "prefer_gpu_0", "native_default_2", "model_0", "model_2")
TRACK_B_NATIVE_ARMS = ("model_0_estcard", "model_2_estcard")
TRACK_B_INJECT_MODELS = ("strong_decoupled", "joint_s8", "joint_s10", "joint_s10_qerr")
TRACK_B_INJECT_ARMS = tuple(f"{m}_w{w}" for m in TRACK_B_INJECT_MODELS for w in (0, 2))


def geomean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v is not None and v > 0]
    if not pos:
        return None
    return float(math.exp(sum(math.log(v) for v in pos) / len(pos)))


def cliffs_delta(base_vals: list[float], cand_vals: list[float]) -> float:
    gt = sum(1 for b in base_vals for c in cand_vals if c < b)
    lt = sum(1 for b in base_vals for c in cand_vals if c > b)
    return float((gt - lt) / max(1, len(base_vals) * len(cand_vals)))


def _native_arm_gucs(
    arm: str,
    hw_path: Path,
    native_cfg: dict[str, Any],
    timeout_s: int,
    card_str: str = "",
) -> list[str]:
    base = [
        "SET jit = off",
        "SET pg_strom.device_map = ''",
        "SET pg_strom.device_map_exact_join_order = off",
        "SET pg_strom.device_map_hard_prune = off",
        "SET pg_strom.pinned_inner_buffer_threshold = 0",
        f"SET statement_timeout = '{timeout_s}s'",
    ]
    if arm == "cpu_0":
        return base + ["SET pg_strom.enabled = off", "SET max_parallel_workers_per_gather = 0", "SET pg_strom.cost_adapter = off", "SET pg_strom.card_estimates = ''"]
    if arm == "cpu_2":
        return base + ["SET pg_strom.enabled = off", "SET max_parallel_workers_per_gather = 2", "SET pg_strom.cost_adapter = off", "SET pg_strom.card_estimates = ''"]
    if arm == "prefer_gpu_0":
        g = list(base) + ["SET pg_strom.enabled = on", "SET pg_strom.card_estimates = ''"]
        for k, v in native_cfg["selected_gucs"].items():
            if k not in ("jit", "pg_strom.pinned_inner_buffer_threshold"):
                g.append(f"SET {k} = {v}")
        return g
    if arm == "native_default_2":
        return base + [
            "SET pg_strom.enabled = on",
            "SET pg_strom.cpu_fallback = off",
            "SET pg_strom.cost_adapter = off",
            "SET pg_strom.card_estimates = ''",
            "SET max_parallel_workers_per_gather = 2",
        ]
    if arm in ("model_0", "model_2"):
        w = 2 if arm.endswith("_2") else 0
        return base + [
            "SET pg_strom.enabled = on",
            "SET pg_strom.cpu_fallback = off",
            "SET pg_strom.cost_adapter = model",
            f"SET pg_strom.cost_model_config = '{hw_path.resolve()}'",
            "SET pg_strom.card_estimates = ''",
            f"SET max_parallel_workers_per_gather = {w}",
        ]
    if arm in ("model_0_estcard", "model_2_estcard"):
        w = 2 if "_2_" in arm else 0
        return base + [
            "SET pg_strom.enabled = on",
            "SET pg_strom.cpu_fallback = off",
            "SET pg_strom.cost_adapter = model",
            f"SET pg_strom.cost_model_config = '{hw_path.resolve()}'",
            f"SET pg_strom.card_estimates = '{card_str}'",
            f"SET max_parallel_workers_per_gather = {w}",
        ]
    raise ValueError(f"Unknown native arm: {arm}")


def _wait_pg_ready(env: Any, bench: str, max_wait_s: float = 20.0) -> bool:
    """当原生臂触发后端崩溃重启时等待 PostgreSQL 完成恢复，防止波及后续无辜查询。"""
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) < max_wait_s:
        r = run_psql(env, bench, ["SELECT 1"], timeout_s=5)
        if r.rc == 0:
            return True
        time.sleep(0.5)
    return False


def _exec_guc_once(env: Any, bench: str, sql: str, gucs: list[str], timeout_s: int) -> dict[str, Any]:
    stmt = f"EXPLAIN (ANALYZE, FORMAT JSON, VERBOSE, BUFFERS) {sql}"
    res = run_psql(env, bench, list(gucs) + [stmt], timeout_s=timeout_s + 10)
    if res.rc != 0 or not res.out.strip():
        err_s = str(res.err or "").strip()
        is_to = (res.rc == 124) or ("timeout" in err_s.lower()) or ("canceling statement" in err_s.lower())
        is_toast = ("xpu_textlib" in err_s.lower()) or ("compressed" in err_s.lower()) or ("toast" in err_s.lower())
        is_crash = ("closed the connection" in err_s.lower()) or ("terminating connection" in err_s.lower()) or ("recovery mode" in err_s.lower()) or ("连接被拒绝" in err_s)
        if is_crash:
            _wait_pg_ready(env, bench, max_wait_s=20.0)
        return {
            "status": "timeout" if is_to else ("toast_error" if is_toast else ("backend_crash" if is_crash else "error")),
            "error": err_s[:280],
            "execution_ms": None,
            "planning_ms": None,
            "gucs_used": gucs,
        }
    doc = json.loads(res.out)[0]
    txt = json.dumps(doc)
    gpu_used = any(k in txt for k in ("GpuScan", "GpuJoin", "GpuPreAgg"))
    total_cost = float(doc.get("Plan", {}).get("Total Cost", 0.0))
    return {
        "status": "ok",
        "execution_ms": float(doc.get("Execution Time", 0.0)),
        "planning_ms": float(doc.get("Planning Time", 0.0)),
        "total_plan_cost": total_cost,
        "gpu_used": gpu_used,
        "plan_sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16],
        "explain_doc": doc,
        "gucs_used": gucs,
    }


def _verify_digest(env: Any, bench: str, sql: str, gucs: list[str], ref_dig: tuple[int, int] | None) -> dict[str, Any]:
    try:
        n, h, res = result_digest(env, bench, sql, gucs)
        if res.rc != 0:
            return {"n": None, "hash": None, "digest_match": False}
        ok = (ref_dig is None) or ((int(n), int(h)) == ref_dig)
        return {"n": int(n), "hash": int(h), "digest_match": bool(ok)}
    except Exception:
        return {"n": None, "hash": None, "digest_match": False}


def _compare_paired(qids: list[str], base_map: dict[str, float], cand_map: dict[str, float]) -> dict[str, Any]:
    paired = [q for q in qids if q in base_map and q in cand_map and base_map[q] > 0 and cand_map[q] > 0]
    if not paired:
        return {"n_paired": 0}
    b_vals = [base_map[q] for q in paired]
    c_vals = [cand_map[q] for q in paired]
    gb, gc = geomean(b_vals), geomean(c_vals)
    ratios = [b / c for b, c in zip(b_vals, c_vals)]
    rel_drops = [(b - c) / b for b, c in zip(b_vals, c_vals)]
    log_diffs = [math.log(b) - math.log(c) for b, c in zip(b_vals, c_vals)]
    nonzero = [d for d in log_diffs if abs(d) > 1e-4]

    p_two = p_one = None
    if len(nonzero) >= 5:
        try:
            p_two = float(wilcoxon(nonzero, alternative="two-sided").pvalue)
            p_one = float(wilcoxon(nonzero, alternative="greater").pvalue)
        except Exception:
            pass

    wins = sum(1 for r in ratios if r > 1.05)
    losses = sum(1 for r in ratios if r < (1.0 / 1.05))
    ties = len(paired) - wins - losses
    med_drop_pct = round(100.0 * float(statistics.median(rel_drops)), 2)
    return {
        "n_paired": len(paired),
        "base_geomean_ms": round(gb, 3) if gb else None,
        "cand_geomean_ms": round(gc, 3) if gc else None,
        "geomean_speedup": round(gb / gc, 4) if (gb and gc) else None,
        "total_base_ms": round(sum(b_vals), 2),
        "total_cand_ms": round(sum(c_vals), 2),
        "total_speedup": round(sum(b_vals) / sum(c_vals), 4),
        "median_rel_drop_pct": med_drop_pct,
        "cliffs_delta": round(cliffs_delta(b_vals, c_vals), 4),
        "wilcoxon_p_two_sided": round(p_two, 5) if p_two is not None else None,
        "wilcoxon_p_one_sided_faster": round(p_one, 5) if p_one is not None else None,
        "prereg_gate_pass": bool(p_one is not None and p_one < 0.05 and med_drop_pct >= 15.0),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def _arm_summary(qids: list[str], arm_recs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    present = [arm_recs[q] for q in qids if q in arm_recs]
    ok = [r for r in present if r.get("status") == "ok" and r.get("median_exec_ms") is not None]
    ms = [float(r["median_exec_ms"]) for r in ok]
    s_ms = sorted(ms)
    return {
        "n_requested": len(qids),
        "n_ok": len(ok),
        "n_digest_ok": sum(1 for r in ok if r.get("digest_match", False)),
        "n_toast_err": sum(1 for r in present if r.get("status") == "toast_error"),
        "n_timeout": sum(1 for r in present if r.get("status") == "timeout"),
        "n_other_err": sum(1 for r in present if r.get("status") not in ("ok", "toast_error", "timeout")),
        "n_fallbacks": sum(1 for r in ok if r.get("fallback_used", False)),
        "n_gpu_used": sum(1 for r in ok if r.get("gpu_used", False)),
        "geomean_exec_ms": round(geomean(ms), 3) if ms else None,
        "median_exec_ms": round(float(statistics.median(ms)), 3) if ms else None,
        "p90_exec_ms": round(float(s_ms[int(0.9 * (len(s_ms) - 1))]), 3) if s_ms else None,
        "total_exec_ms": round(sum(ms), 2) if ms else None,
        "median_search_ms": round(float(statistics.median(r["search_ms"] for r in ok if r.get("search_ms") is not None)), 2) if any(r.get("search_ms") is not None for r in ok) else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-test", action="store_true", required=True)
    ap.add_argument("--coverage-dir", required=True, help="Output dir from stage11_test_coverage.py")
    ap.add_argument("--out", required=True, help="Output dir under results_local/stage11/")
    ap.add_argument("--qerr-ckpt", default=str(CARD_S10_QERR_DEFAULT))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--timeout-s", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--recover-from", default="", help="Reuse clean queries from a prior run, re-running only PG recovery-affected queries")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if not args.allow_test:
        raise SystemExit("Must pass --allow-test")

    cov_dir = Path(args.coverage_dir).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_wall0 = time.perf_counter()

    splits_data = load_splits(SPLITS_PATH)
    cov_summary = json.loads((cov_dir / "summary.json").read_text(encoding="utf-8"))
    test_bscans = json.loads((cov_dir / "test_base_scans.json").read_text(encoding="utf-8"))["queries"]
    test_preagg = json.loads((cov_dir / "test_preagg_mask.json").read_text(encoding="utf-8"))["gpu_preagg_allowed"]

    cpu_plans: dict[str, dict[str, Any]] = {}
    cpu_digests: dict[str, tuple[int, int]] = {}
    for line in (cov_dir / "cpu_reference.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        qk = f"{r['query']['bench']}:{int(r['query']['id'])}"
        cpu_plans[qk] = r["actual"]["plan"]
        cpu_digests[qk] = (int(r["result"]["n"]), int(r["result"]["hash"]))

    q_meta = {r["query_id"]: r for r in cov_summary["queries"]}
    all_qids = [r["query_id"] for r in cov_summary["queries"]]
    elig_qids = list(cov_summary["cohorts"]["joint_injection_eligible"])
    for qk in all_qids:
        b, qn = qk.split(":")
        assert assert_allowed(splits_data, b, qn, allow_test=True) == "test"

    env = load_env(ROOT / "configs" / "local.yaml")
    cat = load_catalog_stats(CATALOG_PATH)
    cap = json.loads(CAP_MASK_PATH.read_text(encoding="utf-8"))
    native_cfg = json.loads(NATIVE_CFG_PATH.read_text(encoding="utf-8"))

    # 加载全部冻结模型（零修改、eval+no_grad）
    cm, est_s8, _ = load_stage9_models(HW_PATH, RESIDUAL_PATH, CARD_S8_PATH)
    est_s10, _ = DiffCardinalityEstimator.load_checkpoint(CARD_S10_DIR_PATH)
    est_s10_qerr, _ = DiffCardinalityEstimator.load_checkpoint(args.qerr_ckpt)
    for em in (est_s10, est_s10_qerr):
        em.eval()
        for p in em.parameters():
            p.requires_grad_(False)

    injector = PlanInjector(env, HW_PATH, timeout_s=args.timeout_s)
    rng = random.Random(args.seed)

    records: dict[tuple[str, str], dict[str, Any]] = {}
    rec_path = out_dir / "records.jsonl"
    plans_path = out_dir / "explain_plans.jsonl"

    if args.summarize_only:
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                records[(r["query_id"], r["arm"])] = r
    else:
        prev_recs: dict[str, list[dict[str, Any]]] = {}
        prev_plans: dict[str, list[dict[str, Any]]] = {}
        if args.recover_from.strip():
            pdir = Path(args.recover_from).resolve()
            for line in (pdir / "records.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    prev_recs.setdefault(r["query_id"], []).append(r)
            if (pdir / "explain_plans.jsonl").exists():
                for line in (pdir / "explain_plans.jsonl").read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        p = json.loads(line)
                        prev_plans.setdefault(p["query_id"], []).append(p)

        with rec_path.open("w", encoding="utf-8") as rf, plans_path.open("w", encoding="utf-8") as pf:
            for idx, qk in enumerate(all_qids, 1):
                qm = q_meta[qk]
                bench, qnum = qk.split(":")
                tier = qm["tier"]

                # 若指定 --recover-from 且该查询先前未受 PG 恢复中断（cpu_0 正常或本身 cpu_ref_failed），直接继承
                if qk in prev_recs:
                    cpu0_prev = next((r for r in prev_recs[qk] if r["arm"] == "cpu_0"), None)
                    was_recovery_hit = bool(
                        cpu0_prev is not None
                        and tier != "cpu_ref_failed"
                        and cpu0_prev.get("status") != "ok"
                    )
                    if not was_recovery_hit:
                        for r in prev_recs[qk]:
                            records[(r["query_id"], r["arm"])] = r
                            rf.write(json.dumps(r, ensure_ascii=False) + "\n")
                        for p in prev_plans.get(qk, []):
                            pf.write(json.dumps(p, ensure_ascii=False) + "\n")
                        rf.flush()
                        pf.flush()
                        print(f"[{idx:2d}/{len(all_qids)}] {qk:9s} [KEPT]", flush=True)
                        continue

                _wait_pg_ready(env, bench, max_wait_s=20.0)
                sql_path = ROOT / qm["sql"]
                sql = sql_path.read_text(encoding="utf-8").strip().rstrip(";")
                ref_dig = cpu_digests.get(qk)

                # 若纯 CPU 参照失败则直接记录并跳过
                if tier == "cpu_ref_failed":
                    for arm in TRACK_A_ARMS:
                        rec = {"query_id": qk, "bench": bench, "split": "test", "tier": tier, "arm": arm, "status": "cpu_ref_failed"}
                        records[(qk, arm)] = rec
                        rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    rf.flush()
                    print(f"[{idx:2d}/{len(all_qids)}] {qk:9s} | CPU_REF_FAILED", flush=True)
                    continue

                # 1. 准备该查询的所有待测臂（Track A 全部 43 条都有；Track B 仅限 joint_injection_eligible）
                active_arms: list[str] = list(TRACK_A_ARMS)
                arm_kind: dict[str, str] = {a: "native" for a in TRACK_A_ARMS}
                arm_gucs: dict[str, list[str]] = {
                    a: _native_arm_gucs(a, HW_PATH, native_cfg, args.timeout_s) for a in TRACK_A_ARMS
                }
                search_outs: dict[str, Any] = {}
                preflights: dict[str, dict[str, Any]] = {}
                card_strs: dict[str, str] = {}

                if tier == "joint_injection_eligible":
                    sc = test_bscans[qk]
                    g = build_query_graph_from_file(
                        sql_path,
                        bench=bench,
                        query_id=qnum,
                        catalog_stats=cat,
                        scan_rows={a: v["plan_rows"] for a, v in sc.items()},
                        scan_widths={a: v["width"] for a, v in sc.items()},
                        capability_mask=cap,
                    )
                    # 按预注册静态 EXPLAIN 能力探测结果设置未知 test 查询的 GPU 预聚合掩码（与阶段 5 同口径）
                    if g.has_aggregation:
                        g.gpu_preaggregation_allowed = bool(test_preagg.get(qk, False))

                    with torch.no_grad():
                        cc_s8 = est_s8.predict_all_connected_subsets(g)
                        cc_s10 = est_s10.predict_all_connected_subsets(g)
                        cc_qerr = est_s10_qerr.predict_all_connected_subsets(g)

                    cs_s8 = ";".join(f"{','.join(k)}={v:.2f}" for k, v in sorted(cc_s8.items()))
                    cs_s10 = ";".join(f"{','.join(k)}={v:.2f}" for k, v in sorted(cc_s10.items()))
                    cs_qerr = ";".join(f"{','.join(k)}={v:.2f}" for k, v in sorted(cc_qerr.items()))

                    for a in TRACK_B_NATIVE_ARMS:
                        active_arms.append(a)
                        arm_kind[a] = "native"
                        arm_gucs[a] = _native_arm_gucs(a, HW_PATH, native_cfg, args.timeout_s, card_str=cs_s8)

                    cpu_dp = encode_explain_plan(g, cpu_plans[qk])
                    model_bundles = [
                        ("strong_decoupled", est_s8, cc_s8, cs_s8),
                        ("joint_s8", est_s8, cc_s8, cs_s8),
                        ("joint_s10", est_s10, cc_s10, cs_s10),
                        ("joint_s10_qerr", est_s10_qerr, cc_qerr, cs_qerr),
                    ]
                    for m_name, est_m, ccache_m, cstr_m in model_bundles:
                        for w in (0, 2):
                            arm = f"{m_name}_w{w}"
                            active_arms.append(arm)
                            arm_kind[arm] = "inject"
                            card_strs[arm] = cstr_m
                            cfg = SearchConfig(
                                restarts=4,
                                steps_per_restart=35,
                                local_refine_max_steps=30,
                                workers=w,
                                seed=42,
                            )
                            if m_name == "strong_decoupled":
                                s_out = StrongDecoupledSearcher(cm, est_m, cfg).search(
                                    g, cpu_dp, workers=w, card_cache=ccache_m,
                                )
                            else:
                                s_out = JointPlanSearcher(cm, est_m, cfg).search(
                                    g, config=cfg, card_cache=ccache_m,
                                )
                            search_outs[arm] = s_out
                            preflights[arm] = injector.preflight_candidates(bench, sql, s_out.candidates)

                # 2. 构造去重执行键（同轮内完全相同的直接注入计划共享读数；原生臂各自独立执行）
                arm_pkey: dict[str, tuple[Any, ...]] = {}
                pkey_to_arm: dict[tuple[Any, ...], str] = {}
                for arm in active_arms:
                    if arm_kind[arm] == "inject":
                        w = 2 if arm.endswith("_w2") else 0
                        pf_r = preflights[arm]
                        if pf_r.get("ok") and pf_r.get("device_map"):
                            pk = ("inject_dm", w, pf_r["device_map"])
                        else:
                            pk = ("inject_fb", arm)
                    else:
                        pk = ("native", arm)
                    arm_pkey[arm] = pk
                    if pk not in pkey_to_arm:
                        pkey_to_arm[pk] = arm

                unique_pks = list(pkey_to_arm.keys())
                pk_runs: dict[tuple[Any, ...], list[dict[str, Any]]] = {pk: [] for pk in unique_pks}
                pk_failed_early: set[tuple[Any, ...]] = set()

                for _rep in range(args.reps):
                    order = [pk for pk in unique_pks if pk not in pk_failed_early]
                    rng.shuffle(order)
                    for pk in order:
                        rep_arm = pkey_to_arm[pk]
                        if arm_kind[rep_arm] == "inject":
                            w = 2 if rep_arm.endswith("_w2") else 0
                            ex = injector.execute_once(
                                bench,
                                sql,
                                preflights[rep_arm],
                                fallback_workers=w,
                                fallback_card_str=card_strs[rep_arm],
                                allow_fallback=True,
                            )
                        else:
                            ex = _exec_guc_once(env, bench, sql, arm_gucs[rep_arm], timeout_s=args.timeout_s)
                        pk_runs[pk].append(ex)
                        # 若原生臂报 TOAST 错或超时，避免后续 2 轮重复空等 60s
                        if ex.get("status") != "ok":
                            pk_failed_early.add(pk)
                            if ex.get("status") == "backend_crash" or ("closed the connection" in str(ex.get("error") or "").lower()):
                                _wait_pg_ready(env, bench, max_wait_s=20.0)

                # 3. 逐唯一执行键核对结果摘要并写盘
                pk_dig: dict[tuple[Any, ...], dict[str, Any]] = {}
                for pk, runs in pk_runs.items():
                    ok_runs = [r for r in runs if r.get("status") == "ok"]
                    if len(ok_runs) == args.reps:
                        med_ms = float(statistics.median(r["execution_ms"] for r in ok_runs))
                        rep_best = min(ok_runs, key=lambda r: abs(r["execution_ms"] - med_ms))
                        if pk[0] == "native" and pk[1] == "cpu_0" and ref_dig is not None:
                            pk_dig[pk] = {"n": ref_dig[0], "hash": ref_dig[1], "digest_match": True}
                        else:
                            pk_dig[pk] = _verify_digest(env, bench, sql, rep_best["gucs_used"], ref_dig)
                    else:
                        pk_dig[pk] = {"n": None, "hash": None, "digest_match": False}

                for arm in active_arms:
                    pk = arm_pkey[arm]
                    runs = pk_runs[pk]
                    ok_runs = [r for r in runs if r.get("status") == "ok"]
                    dig = pk_dig[pk]
                    is_inj = (arm_kind[arm] == "inject")
                    s_out = search_outs.get(arm)
                    pf_r = preflights.get(arm)

                    if len(ok_runs) == args.reps:
                        execs = [float(r["execution_ms"]) for r in ok_runs]
                        med_exec = float(statistics.median(execs))
                        med_plan = float(statistics.median(float(r.get("planning_ms") or 0.0) for r in ok_runs))
                        rep_best = min(ok_runs, key=lambda r: abs(r["execution_ms"] - med_exec))
                        status = "ok"
                        err_s = None
                        fb_used = any(r.get("fallback_used", False) for r in ok_runs)
                        gpu_used = bool(rep_best.get("gpu_used", False))
                        plan_sha = rep_best.get("plan_sha256")
                        explain_doc = rep_best.get("explain_doc")
                        plan_cost = rep_best.get("total_plan_cost")
                    else:
                        execs = [r.get("execution_ms") for r in runs]
                        med_exec = None
                        med_plan = None
                        status = next((r.get("status", "error") for r in runs if r.get("status") != "ok"), "error")
                        err_s = next((r.get("error") for r in runs if r.get("error")), None)
                        fb_used = any(r.get("fallback_used", False) for r in runs)
                        gpu_used = False
                        plan_sha = None
                        explain_doc = None
                        plan_cost = None

                    rec = {
                        "query_id": qk,
                        "bench": bench,
                        "split": "test",
                        "tier": tier,
                        "track": "direct_injection" if is_inj else "native_competition",
                        "arm": arm,
                        "status": status,
                        "error": err_s,
                        "digest_match": bool(dig.get("digest_match", False)),
                        "fallback_used": fb_used,
                        "gpu_used": gpu_used,
                        "median_exec_ms": round(med_exec, 3) if med_exec is not None else None,
                        "median_plan_ms": round(med_plan, 3) if med_plan is not None else None,
                        "exec_runs_ms": [round(x, 3) if x is not None else None for x in execs],
                        "total_plan_cost": round(float(plan_cost), 3) if plan_cost is not None else None,
                        "model_best_ms": round(float(s_out.best.total_ms), 3) if s_out is not None else None,
                        "search_ms": round(float(s_out.search_ms), 2) if s_out is not None else None,
                        "preflight_ok": bool(pf_r.get("ok", False)) if pf_r is not None else None,
                        "plan_sha256": plan_sha,
                    }
                    records[(qk, arm)] = rec
                    rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if explain_doc is not None and arm in ("prefer_gpu_0", "native_default_2", "model_2", "strong_decoupled_w2", "joint_s8_w0", "joint_s8_w2", "joint_s10_w0", "joint_s10_w2"):
                        pf.write(json.dumps({"query_id": qk, "arm": arm, "plan": explain_doc}, ensure_ascii=False) + "\n")
                rf.flush()
                pf.flush()

                def _fmt(a: str) -> str:
                    r = records.get((qk, a))
                    if not r:
                        return "    -  "
                    if r.get("status") != "ok":
                        return f"{r['status'][:7]:>7s}"
                    return f"{r['median_exec_ms']:7.1f}"

                if tier == "joint_injection_eligible":
                    def _par_ms(m: str) -> str:
                        r0, r2 = records[(qk, f"{m}_w0")], records[(qk, f"{m}_w2")]
                        if r0["status"] != "ok" and r2["status"] != "ok":
                            return "   ERR "
                        pick = r2 if (r2["status"] == "ok" and (r0["status"] != "ok" or r2["model_best_ms"] < r0["model_best_ms"])) else r0
                        return f"{pick['median_exec_ms']:7.1f}"
                    print(
                        f"[{idx:2d}/{len(all_qids)}] {qk:9s} [ELIG] | cpu0={_fmt('cpu_0')} pg0={_fmt('prefer_gpu_0')} "
                        f"nat2={_fmt('native_default_2')} m2={_fmt('model_2')} | sd={_par_ms('strong_decoupled')} "
                        f"s8={_par_ms('joint_s8')} s10={_par_ms('joint_s10')} qerr={_par_ms('joint_s10_qerr')}",
                        flush=True,
                    )
                else:
                    print(
                        f"[{idx:2d}/{len(all_qids)}] {qk:9s} [NAT ] | cpu0={_fmt('cpu_0')} pg0={_fmt('prefer_gpu_0')} "
                        f"nat2={_fmt('native_default_2')} m0={_fmt('model_0')} m2={_fmt('model_2')}",
                        flush=True,
                    )

    # 派生 par 臂（严格沿用阶段 7 冻结规则 theta*=0.00：model_w2 < model_w0 选 w=2）
    all_arm_recs: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in TRACK_A_ARMS + TRACK_B_NATIVE_ARMS + TRACK_B_INJECT_ARMS:
        all_arm_recs[arm] = {q: records[(q, arm)] for q in all_qids if (q, arm) in records}

    # model_par（按原生规划总代价在 model_0 与 model_2 间择小）
    all_arm_recs["model_par"] = {}
    for q in all_qids:
        r0 = records.get((q, "model_0"))
        r2 = records.get((q, "model_2"))
        if r0 and r2 and r0.get("status") == "ok" and r2.get("status") == "ok":
            c0 = r0.get("total_plan_cost") or 1e18
            c2 = r2.get("total_plan_cost") or 1e18
            pick = r2 if c2 < c0 else r0
            all_arm_recs["model_par"][q] = {**pick, "chosen_workers": 2 if c2 < c0 else 0}
        elif r0 and r0.get("status") == "ok":
            all_arm_recs["model_par"][q] = {**r0, "chosen_workers": 0}
        elif r2 and r2.get("status") == "ok":
            all_arm_recs["model_par"][q] = {**r2, "chosen_workers": 2}

    # model_estcard_par
    all_arm_recs["model_estcard_par"] = {}
    for q in elig_qids:
        r0 = records.get((q, "model_0_estcard"))
        r2 = records.get((q, "model_2_estcard"))
        if r0 and r2 and r0.get("status") == "ok" and r2.get("status") == "ok":
            c0 = r0.get("total_plan_cost") or 1e18
            c2 = r2.get("total_plan_cost") or 1e18
            all_arm_recs["model_estcard_par"][q] = r2 if c2 < c0 else r0

    # 直接目标计划 4 组的 par 臂（按阶段 7 冻结灰盒规则 theta*=0.00）
    for m in TRACK_B_INJECT_MODELS:
        all_arm_recs[f"{m}_par"] = {}
        for q in elig_qids:
            r0 = records.get((q, f"{m}_w0"))
            r2 = records.get((q, f"{m}_w2"))
            if r0 and r2 and r0.get("status") == "ok" and r2.get("status") == "ok":
                pick = r2 if r2["model_best_ms"] < r0["model_best_ms"] else r0
                all_arm_recs[f"{m}_par"][q] = {**pick, "chosen_workers": 2 if r2["model_best_ms"] < r0["model_best_ms"] else 0}

    def _ms_map(arm: str) -> dict[str, float]:
        return {
            q: float(r["median_exec_ms"])
            for q, r in all_arm_recs.get(arm, {}).items()
            if r.get("status") == "ok" and r.get("median_exec_ms") is not None and r.get("digest_match", False)
        }

    def _summarize_cohort(name: str, qids: list[str], include_track_b: bool) -> dict[str, Any]:
        arms_to_sum = list(TRACK_A_ARMS) + ["model_par"]
        if include_track_b:
            arms_to_sum += list(TRACK_B_NATIVE_ARMS) + ["model_estcard_par"] + list(TRACK_B_INJECT_ARMS) + [f"{m}_par" for m in TRACK_B_INJECT_MODELS]
        arm_tbl = {a: _arm_summary(qids, all_arm_recs.get(a, {})) for a in arms_to_sum}

        comps: dict[str, Any] = {
            # 四级归因阶梯（§9.5）
            "L2_model_0_vs_L1_prefer_gpu_0": _compare_paired(qids, _ms_map("prefer_gpu_0"), _ms_map("model_0")),
            "L2_model_2_vs_L1_native_default_2": _compare_paired(qids, _ms_map("native_default_2"), _ms_map("model_2")),
            "L2_parallel_model_2_vs_model_0": _compare_paired(qids, _ms_map("model_0"), _ms_map("model_2")),
            "L2_model_par_vs_prefer_gpu_0": _compare_paired(qids, _ms_map("prefer_gpu_0"), _ms_map("model_par")),
            "L2_model_par_vs_cpu_0": _compare_paired(qids, _ms_map("cpu_0"), _ms_map("model_par")),
        }
        if include_track_b:
            comps.update({
                # 更换基础估计器效应（阶段 8 另列）
                "L2b_estcard_0_vs_model_0": _compare_paired(qids, _ms_map("model_0"), _ms_map("model_0_estcard")),
                "L2b_estcard_2_vs_model_2": _compare_paired(qids, _ms_map("model_2"), _ms_map("model_2_estcard")),
                # 第 3 级：阶段 9 联合搜索（冻结阶段 8 估计器）
                "L3_joint_s8_par_vs_prefer_gpu_0": _compare_paired(qids, _ms_map("prefer_gpu_0"), _ms_map("joint_s8_par")),
                "L3_joint_s8_par_vs_native_default_2": _compare_paired(qids, _ms_map("native_default_2"), _ms_map("joint_s8_par")),
                "L3_joint_s8_par_vs_strong_decoupled_par": _compare_paired(qids, _ms_map("strong_decoupled_par"), _ms_map("joint_s8_par")),
                "L3_joint_s8_par_vs_cpu_0": _compare_paired(qids, _ms_map("cpu_0"), _ms_map("joint_s8_par")),
                "L3_joint_s8_par_vs_cpu_2": _compare_paired(qids, _ms_map("cpu_2"), _ms_map("joint_s8_par")),
                "L3_joint_s8_w0_vs_model_0_estcard": _compare_paired(qids, _ms_map("model_0_estcard"), _ms_map("joint_s8_w0")),
                "L3_joint_s8_w2_vs_model_2_estcard": _compare_paired(qids, _ms_map("model_2_estcard"), _ms_map("joint_s8_w2")),
                "L3_joint_s8_par_vs_model_2_estcard": _compare_paired(qids, _ms_map("model_2_estcard"), _ms_map("joint_s8_par")),
                # 第 4 级：阶段 10 方向保真训练（冻结阶段 9 搜索器）
                "L4_joint_s10_par_vs_prefer_gpu_0": _compare_paired(qids, _ms_map("prefer_gpu_0"), _ms_map("joint_s10_par")),
                "L4_joint_s10_par_vs_native_default_2": _compare_paired(qids, _ms_map("native_default_2"), _ms_map("joint_s10_par")),
                "L4_joint_s10_par_vs_strong_decoupled_par": _compare_paired(qids, _ms_map("strong_decoupled_par"), _ms_map("joint_s10_par")),
                "L4_joint_s10_par_vs_cpu_0": _compare_paired(qids, _ms_map("cpu_0"), _ms_map("joint_s10_par")),
                "L4_joint_s10_par_vs_cpu_2": _compare_paired(qids, _ms_map("cpu_2"), _ms_map("joint_s10_par")),
                "L4_joint_s10_par_vs_L3_joint_s8_par": _compare_paired(qids, _ms_map("joint_s8_par"), _ms_map("joint_s10_par")),
                "L4_joint_s10_w0_vs_L3_joint_s8_w0": _compare_paired(qids, _ms_map("joint_s8_w0"), _ms_map("joint_s10_w0")),
                "L4_joint_s10_w2_vs_L3_joint_s8_w2": _compare_paired(qids, _ms_map("joint_s8_w2"), _ms_map("joint_s10_w2")),
                "L4_joint_s10_par_vs_qerr_par": _compare_paired(qids, _ms_map("joint_s10_qerr_par"), _ms_map("joint_s10_par")),
                "L4_joint_s10_w0_vs_qerr_w0": _compare_paired(qids, _ms_map("joint_s10_qerr_w0"), _ms_map("joint_s10_w0")),
                "L4_joint_s10_w2_vs_qerr_w2": _compare_paired(qids, _ms_map("joint_s10_qerr_w2"), _ms_map("joint_s10_w2")),
                "L4_joint_s10_par_vs_model_2_estcard": _compare_paired(qids, _ms_map("model_2_estcard"), _ms_map("joint_s10_par")),
            })
        return {"name": name, "n_queries": len(qids), "arms": arm_tbl, "comparisons": comps}

    summary = {
        "schema": "ggqo.stage11.test-main-eval.v1",
        "wall_clock_s": round(time.perf_counter() - t_wall0, 2),
        "coverage_source": str(cov_dir.relative_to(ROOT)),
        "frozen_models": {
            "cost_residual": str(RESIDUAL_PATH.relative_to(ROOT)),
            "stage8_card": str(CARD_S8_PATH.relative_to(ROOT)),
            "stage10_dir_card": str(CARD_S10_DIR_PATH.relative_to(ROOT)),
            "stage10_qerr_card": str(Path(args.qerr_ckpt).resolve().relative_to(ROOT)),
        },
        "reps": args.reps,
        "timeout_s": args.timeout_s,
        "full_test_43": _summarize_cohort("full_test_43", all_qids, include_track_b=False),
        "eligible_test_all": _summarize_cohort("eligible_test_all", elig_qids, include_track_b=True),
        "eligible_by_bench": {
            b: _summarize_cohort(f"eligible_{b}", [q for q in elig_qids if q.startswith(f"{b}:")], include_track_b=True)
            for b in ("tpcds", "job")
        },
        "full_by_bench": {
            b: _summarize_cohort(f"full_{b}", [q for q in all_qids if q.startswith(f"{b}:")], include_track_b=False)
            for b in ("tpcds", "job")
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ STAGE 11 FORMAL BLIND TEST SUMMARY ================")
    el = summary["eligible_test_all"]
    print(f"\n[ELIGIBLE BLIND TEST n={el['n_queries']}] Arms (ok/req, fb, geomean ms, total ms):")
    for a in ("cpu_0", "cpu_2", "prefer_gpu_0", "native_default_2", "model_0", "model_2", "model_par", "model_2_estcard", "strong_decoupled_par", "joint_s8_par", "joint_s10_qerr_par", "joint_s10_par"):
        st = el["arms"][a]
        print(f"  {a:22s}: ok={st['n_ok']:2d}/{st['n_requested']:2d} dig={st['n_digest_ok']:2d} fb={st['n_fallbacks']:2d} gm={str(st['geomean_exec_ms']):>8s}ms tot={str(st['total_exec_ms']):>9s}ms")
    print("\n[KEY FOUR-LEVEL COMPARISONS ON ELIGIBLE BLIND TEST]:")
    for k, c in el["comparisons"].items():
        print(f"  {k:42s}: n={c.get('n_paired',0):2d} gm={str(c.get('geomean_speedup')):>7s}x tot={str(c.get('total_speedup')):>7s}x med_drop={str(c.get('median_rel_drop_pct')):>6s}% W/L/T={c.get('wins')}/{c.get('losses')}/{c.get('ties')} p1s={c.get('wilcoxon_p_one_sided_faster')} gate={c.get('prereg_gate_pass')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
