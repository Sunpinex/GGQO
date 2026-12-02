#!/usr/bin/env python3
"""阶段 11 步骤 11.5：六大核心模块消融实验（严格对齐《实验设计》§9.5 与 §11.3 第 5 步）。

按顺序完成六组消融：
  1. 挑战一（峰值显存屏障与多趟重扫）：紧显存上限下开/关显存屏障的合法率与遗憾度 + Pinned 多趟触发台阶核对；
  2. 挑战二（数据—算子对偶）：仅优设备 vs 仅优驻留 vs 数据×设备联合（迁移字节、预测与实测对比）；
  3. 挑战三（非可加并发干扰倍率）：实机 N ∈ {1, 2, 4, 8} 多会话并发 PostgreSQL + PG-Strom 吞吐/延迟拐点，
     对照可加模型（ρ=1）与阶段 6 MB2 并发干扰倍率不动点预测误差；
  4. 算子融合计费与标签粒度消融：融合计费不重复 vs 逐边重复计费对盲测延迟预测与 GPU 选用率的影响；
  5. 灰盒残差网消融：纯白盒（use_residual=False）vs 灰盒 513 参数残差（use_residual=True）在盲测实跑计划上的精度与排序；
  6. 方向保真训练目标盲测消融：在 21 条达标盲测查询上补测 cost_value 与 naive_decision，
     与第 2 步已测的 stage8_base / q_error / direction_fidelity 形成完整 5 臂盲测对照。
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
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
from ggqo.costmodel import (  # noqa: E402
    GreyBoxHeteroCostModel,
    load_catalog_stats,
    load_hardware_config,
)
from ggqo.db import run_psql  # noqa: E402
from ggqo.estimator import (  # noqa: E402
    DiffCardinalityEstimator,
    evaluate_discrete_plan,
)
from ggqo.representation import (  # noqa: E402
    _clone_tree,
    build_query_graph_from_file,
    encode_explain_plan,
)
from ggqo.search import (  # noqa: E402
    ALL_SEARCH_BLOCKS,
    JointPlanSearcher,
    PlanInjector,
    SearchConfig,
    load_stage9_models,
)
from ggqo.splits import assert_allowed, load_splits  # noqa: E402

SPLITS_PATH = ROOT / "configs" / "splits.json"
CAP_MASK_PATH = ROOT / "results" / "stage5" / "frozen" / "capability-mask.json"
CATALOG_PATH = ROOT / "configs" / "catalog_stats.json"
HW_PATH = ROOT / "configs" / "hardware_config.json"
RESIDUAL_PATH = ROOT / "configs" / "stage6_residual.pt"
CARD_S8_PATH = ROOT / "configs" / "stage8_cardinality.pt"
BASE_SCANS_S8 = ROOT / "configs" / "stage8_base_scans.json"
STAGE10_CKPT_DIR = ROOT / "results_local" / "stage10" / "train-compare-20261202-2204" / "checkpoints"


def geomean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v is not None and v > 0]
    return float(math.exp(sum(math.log(v) for v in pos) / len(pos))) if pos else None


def q_error(pred: float, actual: float) -> float:
    p = max(1.0, float(pred))
    a = max(1.0, float(actual))
    return max(p / a, a / p)


# =============================================================================
# 消融 1：挑战一（峰值显存屏障与 Pinned 多趟惩罚）
# =============================================================================


def ablation_1_peak_vram_and_multipass(
    hw: dict[str, Any],
    est: DiffCardinalityEstimator,
    cat: dict[str, Any],
    cap: dict[str, Any],
    test_bscans: dict[str, Any],
    test_preagg: dict[str, bool],
    q_meta: dict[str, Any],
) -> dict[str, Any]:
    # 1a. Pinned 多趟触发台阶（开 vs 关）对比 PG-Strom 单卡 1024 MiB 实测分区阈值
    cm_full = GreyBoxHeteroCostModel(hw, use_residual=False)
    sweep_mibs = [128.0, 512.0, 900.0, 1024.0, 1536.0, 2048.0, 3072.0, 4096.0]
    mp_rows = []
    for bm in sweep_mibs:
        mp_on = float(
            cm_full.pinned_multipass_ms(
                build_mibs=torch.tensor([bm]),
                outer_ms=torch.tensor([500.0]),
                q_join=torch.tensor([1.0]),
                pinned_threshold_mib=16.0,
            ).item()
        )
        mp_off = float(
            cm_full.pinned_multipass_ms(
                build_mibs=torch.tensor([bm]),
                outer_ms=torch.tensor([500.0]),
                q_join=torch.tensor([1.0]),
                pinned_threshold_mib=0.0,
            ).item()
        )
        mp_rows.append({
            "build_mib": bm,
            "expected_partitions_1024": int(math.ceil(bm / 1024.0)),
            "multipass_pen_on_ms": round(mp_on, 2),
            "multipass_pen_off_ms": round(mp_off, 2),
        })

    # 1b. 紧显存模拟（将 vram_cap_mib 压缩至 2180 MiB 模拟小显存卡，比较显存屏障开 vs 关的合法率）
    hw_tight_on = copy.deepcopy(hw)
    hw_tight_on["memory"]["vram_cap_mib"] = 2180.0
    hw_tight_off = copy.deepcopy(hw_tight_on)
    hw_tight_off["memory"]["lambda_oom"] = 0.0

    cm_on = GreyBoxHeteroCostModel(hw_tight_on, use_residual=False)
    cm_off = GreyBoxHeteroCostModel(hw_tight_off, use_residual=False)

    probe_qids = [q for q in ("tpcds:7", "job:26", "job:56", "job:57", "job:105") if q in test_bscans]
    tight_rows = []
    for qk in probe_qids:
        b, qn = qk.split(":")
        sc = test_bscans[qk]
        g = build_query_graph_from_file(
            ROOT / q_meta[qk]["sql"], bench=b, query_id=qn, catalog_stats=cat,
            scan_rows={a: v["plan_rows"] for a, v in sc.items()},
            scan_widths={a: v["width"] for a, v in sc.items()},
            capability_mask=cap,
        )
        if g.has_aggregation:
            g.gpu_preaggregation_allowed = bool(test_preagg.get(qk, False))
        cc = est.predict_all_connected_subsets(g)
        cfg = SearchConfig(restarts=3, steps_per_restart=25, local_refine_max_steps=20, workers=2, use_residual=False, seed=42)
        s_on = JointPlanSearcher(cm_on, est, cfg).search(g, config=cfg, card_cache=cc)
        s_off = JointPlanSearcher(cm_off, est, cfg).search(g, config=cfg, card_cache=cc)
        # 在紧显存下核验实际峰值显存是否越线
        safe_on = s_on.best.peak_vram_mib <= 2180.0
        safe_off = s_off.best.peak_vram_mib <= 2180.0
        tight_rows.append({
            "query_id": qk,
            "barrier_on_peak_mib": round(s_on.best.peak_vram_mib, 1),
            "barrier_on_safe": safe_on,
            "barrier_on_ms": round(s_on.best.total_ms, 2),
            "barrier_off_peak_mib": round(s_off.best.peak_vram_mib, 1),
            "barrier_off_safe": safe_off,
            "barrier_off_ms": round(s_off.best.total_ms, 2),
            "barrier_off_rejected_mem": s_off.rejected_memory,
        })

    return {
        "pinned_multipass_step_curve": mp_rows,
        "tight_vram_2180mib_ablation": {
            "n_queries": len(tight_rows),
            "safe_rate_on": round(sum(1 for r in tight_rows if r["barrier_on_safe"]) / max(1, len(tight_rows)), 4),
            "safe_rate_off": round(sum(1 for r in tight_rows if r["barrier_off_safe"]) / max(1, len(tight_rows)), 4),
            "rows": tight_rows,
        },
    }


# =============================================================================
# 消融 2：挑战二（数据—算子对偶：仅设备 vs 仅驻留 vs 联合）
# =============================================================================


def ablation_2_data_device_duality(
    cm: GreyBoxHeteroCostModel,
    est: DiffCardinalityEstimator,
    cat: dict[str, Any],
    cap: dict[str, Any],
    test_bscans: dict[str, Any],
    test_preagg: dict[str, bool],
    q_meta: dict[str, Any],
) -> dict[str, Any]:
    s8_bscan = json.loads(BASE_SCANS_S8.read_text(encoding="utf-8"))["queries"]
    cases = [
        ("tpch:12", ROOT / "data" / "tpch_queries" / "tpch-12.sql", s8_bscan["tpch:12"], frozenset({"lineitem", "orders"}), True),
        ("tpcds:7", ROOT / q_meta["tpcds:7"]["sql"], test_bscans["tpcds:7"], frozenset({"store_sales", "item"}), bool(test_preagg.get("tpcds:7", True))),
    ]
    rows = []
    for qk, sql_p, sc, cache_tbls, preagg_ok in cases:
        b, qn = qk.split(":")
        # 无缓存图（仅设备优化）
        g_nocache = build_query_graph_from_file(
            sql_p, bench=b, query_id=qn, catalog_stats=cat,
            scan_rows={a: v["plan_rows"] for a, v in sc.items()},
            scan_widths={a: v["width"] for a, v in sc.items()},
            capability_mask=cap, cache_available_tables=frozenset(),
        )
        g_nocache.gpu_preaggregation_allowed = preagg_ok
        # 开放缓存图（仅驻留 vs 联合）
        g_cache = build_query_graph_from_file(
            sql_p, bench=b, query_id=qn, catalog_stats=cat,
            scan_rows={a: v["plan_rows"] for a, v in sc.items()},
            scan_widths={a: v["width"] for a, v in sc.items()},
            capability_mask=cap, cache_available_tables=cache_tbls,
        )
        g_cache.gpu_preaggregation_allowed = preagg_ok
        cc = est.predict_all_connected_subsets(g_cache)

        cfg_dev_only = SearchConfig(restarts=4, steps_per_restart=30, local_refine_max_steps=20, workers=0, active_blocks=frozenset({"device", "structure", "direction", "algo", "fusion"}), seed=42)
        s_dev = JointPlanSearcher(cm, est, cfg_dev_only).search(g_nocache, config=cfg_dev_only, card_cache=cc)

        # 仅优驻留（固定全 CPU 算子，仅切换表驻留缓存标志）
        cpu_only_plan = _clone_tree(s_dev.best.plan.root)
        for nd in cpu_only_plan.iter_postorder():
            nd.device = "cpu"
            if nd.is_leaf:
                nd.residency = "cached" if g_cache.can_cache_on_gpu(nd.aliases[0]) else "host"
            else:
                nd.algorithm = "hash"
                nd.fused_with_outer = False
        from ggqo.representation import DiscretePlan
        dp_res_only = DiscretePlan(
            root=cpu_only_plan,
            preagg_device="cpu" if g_cache.has_aggregation else None,
            workers=0,
            residency={a: ("cached" if g_cache.can_cache_on_gpu(a) else "host") for a in g_cache.relations},
        )
        ev_res = evaluate_discrete_plan(g_cache, dp_res_only, est, cm, card_cache=cc)

        cfg_joint = SearchConfig(restarts=4, steps_per_restart=30, local_refine_max_steps=20, workers=0, active_blocks=ALL_SEARCH_BLOCKS, seed=42)
        s_joint = JointPlanSearcher(cm, est, cfg_joint).search(g_cache, config=cfg_joint, card_cache=cc)

        rows.append({
            "query_id": qk,
            "cache_tables": sorted(cache_tbls),
            "device_only_ms": round(s_dev.best.total_ms, 2),
            "device_only_xfer_ms": round(s_dev.best.xfer_ms, 2),
            "residency_only_cpu_ms": round(ev_res["total_ms"], 2),
            "joint_data_device_ms": round(s_joint.best.total_ms, 2),
            "joint_data_device_xfer_ms": round(s_joint.best.xfer_ms, 2),
            "joint_cached_tables_chosen": sorted(a for a, v in s_joint.best.plan.residency.items() if v == "cached"),
            "speedup_joint_vs_device_only": round(s_dev.best.total_ms / max(s_joint.best.total_ms, 1e-3), 3),
            "speedup_joint_vs_residency_only": round(ev_res["total_ms"] / max(s_joint.best.total_ms, 1e-3), 3),
        })
    return {"cases": rows}


# =============================================================================
# 消融 3：挑战三（非可加并发干扰倍率 — 实机多会话并发 N ∈ {1, 2, 4, 8}）
# =============================================================================


def ablation_3_concurrency_interference(env: Any, hw: dict[str, Any]) -> dict[str, Any]:
    """实机执行 N ∈ {1, 2, 4, 8} 并发 GPU 查询会话，对比可加模型 (ρ=1) 与 MB2 干扰倍率不动点模型。"""
    sql = (ROOT / "data" / "tpch_queries" / "tpch-12.sql").read_text(encoding="utf-8").strip().rstrip(";")
    gucs = [
        "SET jit = off",
        "SET pg_strom.enabled = on",
        "SET pg_strom.cpu_fallback = off",
        "SET pg_strom.cost_adapter = off",
        "SET pg_strom.gpu_setup_cost = 0",
        "SET pg_strom.gpu_tuple_cost = 0",
        "SET pg_strom.gpu_operator_cost = 0",
        "SET max_parallel_workers_per_gather = 0",
        "SET statement_timeout = '30s'",
    ]
    stmt = f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"

    def _run_one(_i: int) -> float:
        res = run_psql(env, "tpch", gucs + [stmt], timeout_s=40)
        if res.rc != 0:
            raise RuntimeError(res.err[:200])
        return float(json.loads(res.out)[0]["Execution Time"])

    # 预热 1 次消除冷启动抖动
    _run_one(0)

    cm = GreyBoxHeteroCostModel(hw, use_residual=False)
    levels = (1, 2, 4, 8)
    obs_rows: list[dict[str, Any]] = []
    t1_med: float | None = None

    for n_conc in levels:
        round_latencies: list[float] = []
        round_qps: list[float] = []
        for _rep in range(3):
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_conc) as pool:
                futs = [pool.submit(_run_one, i) for i in range(n_conc)]
                lats = [f.result() for f in futs]
            wall_s = time.perf_counter() - t0
            round_latencies.extend(lats)
            round_qps.append(n_conc / max(wall_s, 1e-4))

        med_ms = float(statistics.median(round_latencies))
        p90_ms = float(sorted(round_latencies)[int(0.9 * (len(round_latencies) - 1))])
        med_qps = float(statistics.median(round_qps))
        if t1_med is None:
            t1_med = med_ms

        # 用阶段 6 MB2 不动点模型预测干扰倍率（n_conc 个同构 GPU 任务重叠）
        t_iso = torch.full((n_conc,), t1_med, dtype=torch.float32)
        gpu_loads = torch.ones((n_conc,), dtype=torch.float32)
        cpu_loads = torch.zeros((n_conc,), dtype=torch.float32)
        q_vec = torch.ones((n_conc,), dtype=torch.float32)
        with torch.no_grad():
            fp = cm.solve_concurrency_fixed_point(t_iso, gpu_loads, cpu_loads, q_vec, differentiable=False)
            pred_mb2_ms = float(fp["adjusted_ms"][0].item())
            pred_rho = float(fp["multipliers"][0].item())
            converged = bool(fp["converged"])

        pred_additive_ms = t1_med  # 可加模型忽略并发争用，预测 ρ ≡ 1
        obs_rows.append({
            "concurrency_N": n_conc,
            "actual_median_ms": round(med_ms, 2),
            "actual_p90_ms": round(p90_ms, 2),
            "actual_slowdown_vs_N1": round(med_ms / t1_med, 3),
            "actual_throughput_qps": round(med_qps, 3),
            "pred_additive_ms": round(pred_additive_ms, 2),
            "pred_mb2_ms": round(pred_mb2_ms, 2),
            "pred_mb2_rho": round(pred_rho, 3),
            "mb2_converged": converged,
            "qerr_additive": round(q_error(pred_additive_ms, med_ms), 3),
            "qerr_mb2": round(q_error(pred_mb2_ms, med_ms), 3),
        })

    # 汇总 N >= 2 并发区间的预测误差对比
    conc_only = [r for r in obs_rows if r["concurrency_N"] >= 2]
    return {
        "query": "tpch:12 (GPU w=0)",
        "levels": obs_rows,
        "mean_qerr_additive_Nge2": round(float(statistics.mean(r["qerr_additive"] for r in conc_only)), 3),
        "mean_qerr_mb2_Nge2": round(float(statistics.mean(r["qerr_mb2"] for r in conc_only)), 3),
        "peak_throughput_N": max(obs_rows, key=lambda r: r["actual_throughput_qps"])["concurrency_N"],
        "peak_throughput_qps": max(r["actual_throughput_qps"] for r in obs_rows),
    }


# =============================================================================
# 消融 4：算子融合计费与标签粒度消融（盲测多表子集）
# =============================================================================


def ablation_4_fusion_accounting(
    cm: GreyBoxHeteroCostModel,
    est: DiffCardinalityEstimator,
    cat: dict[str, Any],
    cap: dict[str, Any],
    test_bscans: dict[str, Any],
    test_preagg: dict[str, bool],
    q_meta: dict[str, Any],
    main_plans: dict[tuple[str, str], dict[str, Any]],
    main_recs: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    probe_qids = [q for q in ("tpcds:7", "job:9", "job:27", "job:56", "job:105") if (q, "joint_s8_w2") in main_plans]
    rows = []
    for qk in probe_qids:
        b, qn = qk.split(":")
        sc = test_bscans[qk]
        g = build_query_graph_from_file(
            ROOT / q_meta[qk]["sql"], bench=b, query_id=qn, catalog_stats=cat,
            scan_rows={a: v["plan_rows"] for a, v in sc.items()},
            scan_widths={a: v["width"] for a, v in sc.items()},
            capability_mask=cap,
        )
        if g.has_aggregation:
            g.gpu_preaggregation_allowed = bool(test_preagg.get(qk, False))
        cc = est.predict_all_connected_subsets(g)
        actual_ms = float(main_recs[(qk, "joint_s8_w2")]["median_exec_ms"])
        # 构造融合开启 vs 融合关闭（重复计费）的同一计划评估
        cfg_fus_on = SearchConfig(restarts=4, steps_per_restart=35, local_refine_max_steps=30, workers=2, active_blocks=ALL_SEARCH_BLOCKS, seed=42)
        s_on = JointPlanSearcher(cm, est, cfg_fus_on).search(g, config=cfg_fus_on, card_cache=cc)
        dp_unfused = copy.deepcopy(s_on.best.plan)
        for nd in dp_unfused.root.iter_postorder():
            if not nd.is_leaf:
                nd.fused_with_outer = False
        ev_unfused = evaluate_discrete_plan(g, dp_unfused, est, cm, card_cache=cc)

        # 同时比较关闭 fusion 块搜索时 GPU 算子占比变化
        cfg_fus_off = SearchConfig(restarts=4, steps_per_restart=35, local_refine_max_steps=30, workers=2, active_blocks=ALL_SEARCH_BLOCKS - {"fusion"}, seed=42)
        s_off = JointPlanSearcher(cm, est, cfg_fus_off).search(g, config=cfg_fus_off, card_cache=cc)

        def _gpu_frac(dp) -> float:
            nds = list(dp.root.iter_postorder())
            return sum(1 for n in nds if n.device == "gpu") / max(1, len(nds))

        rows.append({
            "query_id": qk,
            "actual_exec_ms": round(actual_ms, 2),
            "fused_model_ms": round(s_on.best.total_ms, 2),
            "unfused_double_count_ms": round(ev_unfused["total_ms"], 2),
            "double_count_inflation_pct": round(100.0 * (ev_unfused["total_ms"] - s_on.best.total_ms) / max(s_on.best.total_ms, 1e-3), 2),
            "qerr_fused": round(q_error(s_on.best.total_ms, actual_ms), 3),
            "qerr_unfused": round(q_error(ev_unfused["total_ms"], actual_ms), 3),
            "gpu_frac_fusion_on": round(_gpu_frac(s_on.best.plan), 3),
            "gpu_frac_fusion_off": round(_gpu_frac(s_off.best.plan), 3),
        })
    return {
        "n_queries": len(rows),
        "mean_double_count_inflation_pct": round(float(statistics.mean(r["double_count_inflation_pct"] for r in rows)), 2) if rows else None,
        "mean_qerr_fused": round(float(statistics.mean(r["qerr_fused"] for r in rows)), 3) if rows else None,
        "mean_qerr_unfused": round(float(statistics.mean(r["qerr_unfused"] for r in rows)), 3) if rows else None,
        "rows": rows,
    }


# =============================================================================
# 消融 5：灰盒残差网消融（纯白盒 vs 灰盒残差在盲测实跑计划上的精度与排序）
# =============================================================================


def ablation_5_whitebox_vs_greybox_on_test(
    hw: dict[str, Any],
    cm_grey: GreyBoxHeteroCostModel,
    est: DiffCardinalityEstimator,
    cat: dict[str, Any],
    cap: dict[str, Any],
    test_bscans: dict[str, Any],
    test_preagg: dict[str, bool],
    q_meta: dict[str, Any],
    main_plans: dict[tuple[str, str], dict[str, Any]],
    main_recs: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    cm_white = GreyBoxHeteroCostModel(hw, use_residual=False)
    cm_white.eval()

    qes_w, qes_g = [], []
    res_w, res_g = [], []
    by_q: dict[str, list[tuple[float, float, float]]] = {}  # q -> [(actual, white, grey)]

    eval_arms = ("strong_decoupled_w2", "joint_s8_w0", "joint_s8_w2", "joint_s10_w0", "joint_s10_w2")
    graphs: dict[str, Any] = {}
    ccaches: dict[str, dict] = {}

    for (qk, arm), plan_doc in main_plans.items():
        if arm not in eval_arms or qk not in test_bscans:
            continue
        rec = main_recs.get((qk, arm))
        if not rec or rec.get("status") != "ok" or not rec.get("median_exec_ms"):
            continue
        if qk not in graphs:
            b, qn = qk.split(":")
            sc = test_bscans[qk]
            g = build_query_graph_from_file(
                ROOT / q_meta[qk]["sql"], bench=b, query_id=qn, catalog_stats=cat,
                scan_rows={a: v["plan_rows"] for a, v in sc.items()},
                scan_widths={a: v["width"] for a, v in sc.items()},
                capability_mask=cap,
            )
            if g.has_aggregation:
                g.gpu_preaggregation_allowed = bool(test_preagg.get(qk, False))
            graphs[qk] = g
            ccaches[qk] = est.predict_all_connected_subsets(g)

        g = graphs[qk]
        try:
            dp = encode_explain_plan(g, plan_doc)
        except Exception:
            continue
        dp.workers = 2 if arm.endswith("_w2") else 0
        act = float(rec["median_exec_ms"])
        pw = float(evaluate_discrete_plan(g, dp, est, cm_white, use_residual=False, card_cache=ccaches[qk])["total_ms"])
        pg = float(evaluate_discrete_plan(g, dp, est, cm_grey, use_residual=True, card_cache=ccaches[qk])["total_ms"])
        qes_w.append(q_error(pw, act))
        qes_g.append(q_error(pg, act))
        res_w.append(abs(pw - act) / max(act, 1.0))
        res_g.append(abs(pg - act) / max(act, 1.0))
        by_q.setdefault(qk, []).append((act, pw, pg))

    # 组内成对排序准确率（仅比较耗时差 >= 10% 的计划对）
    pair_tot = pair_w = pair_g = 0
    for qk, triples in by_q.items():
        for i in range(len(triples)):
            for j in range(i + 1, len(triples)):
                a1, w1, g1 = triples[i]
                a2, w2, g2 = triples[j]
                if max(a1, a2) / max(min(a1, a2), 1e-3) < 1.10:
                    continue
                pair_tot += 1
                if (a1 - a2) * (w1 - w2) > 0:
                    pair_w += 1
                if (a1 - a2) * (g1 - g2) > 0:
                    pair_g += 1

    return {
        "n_blind_test_plans": len(qes_w),
        "whitebox_median_qerr": round(float(statistics.median(qes_w)), 3) if qes_w else None,
        "greybox_median_qerr": round(float(statistics.median(qes_g)), 3) if qes_g else None,
        "whitebox_p90_qerr": round(float(sorted(qes_w)[int(0.9 * (len(qes_w) - 1))]), 3) if qes_w else None,
        "greybox_p90_qerr": round(float(sorted(qes_g)[int(0.9 * (len(qes_g) - 1))]), 3) if qes_g else None,
        "whitebox_medre_pct": round(100.0 * float(statistics.median(res_w)), 2) if res_w else None,
        "greybox_medre_pct": round(100.0 * float(statistics.median(res_g)), 2) if res_g else None,
        "pairwise_total": pair_tot,
        "whitebox_pairwise_acc": round(pair_w / pair_tot, 4) if pair_tot else None,
        "greybox_pairwise_acc": round(pair_g / pair_tot, 4) if pair_tot else None,
    }


# =============================================================================
# 消融 6：方向保真训练目标在盲测集上的完整 5 臂对照（补测 cost_value & naive_decision）
# =============================================================================


def ablation_6_direction_objectives_on_test(
    env: Any,
    cm: GreyBoxHeteroCostModel,
    cat: dict[str, Any],
    cap: dict[str, Any],
    test_bscans: dict[str, Any],
    test_preagg: dict[str, bool],
    q_meta: dict[str, Any],
    elig_qids: list[str],
    cpu_digests: dict[str, tuple[int, int]],
    main_recs: dict[tuple[str, str], dict[str, Any]],
    *,
    reps: int = 3,
    timeout_s: int = 30,
) -> dict[str, Any]:
    extra_models = {}
    for m_name in ("cost_value", "naive_decision"):
        p = STAGE10_CKPT_DIR / f"{m_name}_seed42.pt"
        em, _ = DiffCardinalityEstimator.load_checkpoint(p)
        em.eval()
        for par in em.parameters():
            par.requires_grad_(False)
        extra_models[m_name] = em

    injector = PlanInjector(env, HW_PATH, timeout_s=timeout_s)
    rng = random.Random(42)
    extra_recs: dict[tuple[str, str], dict[str, Any]] = {}

    for idx, qk in enumerate(elig_qids, 1):
        b, qn = qk.split(":")
        sql_path = ROOT / q_meta[qk]["sql"]
        sql = sql_path.read_text(encoding="utf-8").strip().rstrip(";")
        sc = test_bscans[qk]
        g = build_query_graph_from_file(
            sql_path, bench=b, query_id=qn, catalog_stats=cat,
            scan_rows={a: v["plan_rows"] for a, v in sc.items()},
            scan_widths={a: v["width"] for a, v in sc.items()},
            capability_mask=cap,
        )
        if g.has_aggregation:
            g.gpu_preaggregation_allowed = bool(test_preagg.get(qk, False))

        arms = [f"{m}_w{w}" for m in ("cost_value", "naive_decision") for w in (0, 2)]
        s_outs, pfs, cstrs = {}, {}, {}
        for m_name, em in extra_models.items():
            cc = em.predict_all_connected_subsets(g)
            cstr = ";".join(f"{','.join(k)}={v:.2f}" for k, v in sorted(cc.items()))
            for w in (0, 2):
                arm = f"{m_name}_w{w}"
                cfg = SearchConfig(restarts=4, steps_per_restart=35, local_refine_max_steps=30, workers=w, seed=42)
                s_outs[arm] = JointPlanSearcher(cm, em, cfg).search(g, config=cfg, card_cache=cc)
                pfs[arm] = injector.preflight_candidates(b, sql, s_outs[arm].candidates)
                cstrs[arm] = cstr

        # 按唯一可执行计划去重交错实测
        arm_pk, pk_rep = {}, {}
        for arm in arms:
            w = 2 if arm.endswith("_w2") else 0
            pk = ("dm", w, pfs[arm]["device_map"]) if (pfs[arm].get("ok") and pfs[arm].get("device_map")) else ("fb", arm)
            arm_pk[arm] = pk
            pk_rep.setdefault(pk, arm)

        pk_runs: dict[tuple, list[dict]] = {pk: [] for pk in pk_rep}
        for _r in range(reps):
            order = list(pk_rep.keys())
            rng.shuffle(order)
            for pk in order:
                rep_arm = pk_rep[pk]
                w = 2 if rep_arm.endswith("_w2") else 0
                pk_runs[pk].append(
                    injector.execute_once(b, sql, pfs[rep_arm], fallback_workers=w, fallback_card_str=cstrs[rep_arm], allow_fallback=True)
                )

        ref_dig = cpu_digests.get(qk)
        pk_dig = {}
        for pk, runs in pk_runs.items():
            ok_r = [r for r in runs if r["status"] == "ok"]
            if len(ok_r) == reps:
                med = float(statistics.median(r["execution_ms"] for r in ok_r))
                best_r = min(ok_r, key=lambda r: abs(r["execution_ms"] - med))
                try:
                    pk_dig[pk] = injector.verify_digest(b, sql, best_r["gucs_used"], ref_dig)
                except Exception:
                    pk_dig[pk] = {"digest_match": False}
            else:
                pk_dig[pk] = {"digest_match": False}

        for arm in arms:
            pk = arm_pk[arm]
            ok_r = [r for r in pk_runs[pk] if r["status"] == "ok"]
            extra_recs[(qk, arm)] = {
                "status": "ok" if len(ok_r) == reps else "error",
                "digest_match": bool(pk_dig[pk].get("digest_match", False)),
                "fallback_used": any(r.get("fallback_used", False) for r in pk_runs[pk]),
                "model_best_ms": round(float(s_outs[arm].best.total_ms), 3),
                "median_exec_ms": round(float(statistics.median(r["execution_ms"] for r in ok_r)), 3) if len(ok_r) == reps else None,
            }
        print(f"  [Abl6 {idx:2d}/{len(elig_qids)}] {qk:9s}: cval_w2={extra_recs[(qk,'cost_value_w2')]['median_exec_ms']} ndec_w2={extra_recs[(qk,'naive_decision_w2')]['median_exec_ms']}", flush=True)

    # 汇总 5 组估计器在 21 条盲测上的 w0 / w2 / par 几何均值与总耗时
    arm_map = {
        "stage8_base": (main_recs, "joint_s8"),
        "q_error": (main_recs, "joint_s10_qerr"),
        "cost_value": (extra_recs, "cost_value"),
        "naive_decision": (extra_recs, "naive_decision"),
        "direction_fidelity": (main_recs, "joint_s10"),
    }
    summary_5: dict[str, Any] = {}
    par_ms_maps: dict[str, dict[str, float]] = {}
    w0_ms_maps: dict[str, dict[str, float]] = {}
    w2_ms_maps: dict[str, dict[str, float]] = {}

    for label, (src, pref) in arm_map.items():
        w0_m, w2_m, par_m = {}, {}, {}
        fbs = 0
        for qk in elig_qids:
            r0, r2 = src.get((qk, f"{pref}_w0")), src.get((qk, f"{pref}_w2"))
            if r0 and r0.get("status") == "ok" and r0.get("median_exec_ms") and r0.get("digest_match", True):
                w0_m[qk] = float(r0["median_exec_ms"])
                if r0.get("fallback_used"):
                    fbs += 1
            if r2 and r2.get("status") == "ok" and r2.get("median_exec_ms") and r2.get("digest_match", True):
                w2_m[qk] = float(r2["median_exec_ms"])
                if r2.get("fallback_used"):
                    fbs += 1
            if qk in w0_m and qk in w2_m:
                par_m[qk] = w2_m[qk] if r2["model_best_ms"] < r0["model_best_ms"] else w0_m[qk]
        w0_ms_maps[label], w2_ms_maps[label], par_ms_maps[label] = w0_m, w2_m, par_m
        summary_5[label] = {
            "n_ok_par": len(par_m),
            "fallbacks": fbs,
            "w0_geomean_ms": round(geomean(list(w0_m.values())), 2) if w0_m else None,
            "w2_geomean_ms": round(geomean(list(w2_m.values())), 2) if w2_m else None,
            "par_geomean_ms": round(geomean(list(par_m.values())), 2) if par_m else None,
            "par_total_ms": round(sum(par_m.values()), 1) if par_m else None,
        }

    # 配对比较 direction_fidelity vs 其余 4 组
    comps = {}
    for base_lbl in ("stage8_base", "q_error", "cost_value", "naive_decision"):
        for mode_lbl, mp in (("w0", w0_ms_maps), ("w2", w2_ms_maps), ("par", par_ms_maps)):
            paired = [q for q in elig_qids if q in mp[base_lbl] and q in mp["direction_fidelity"]]
            b_v = [mp[base_lbl][q] for q in paired]
            c_v = [mp["direction_fidelity"][q] for q in paired]
            diffs = [math.log(b) - math.log(c) for b, c in zip(b_v, c_v) if abs(math.log(b) - math.log(c)) > 1e-4]
            p1 = float(wilcoxon(diffs, alternative="greater").pvalue) if len(diffs) >= 5 else None
            comps[f"dir_vs_{base_lbl}_{mode_lbl}"] = {
                "n_paired": len(paired),
                "geomean_speedup": round(geomean(b_v) / geomean(c_v), 4) if paired else None,
                "total_speedup": round(sum(b_v) / sum(c_v), 4) if paired else None,
                "wilcoxon_p_1s": round(p1, 5) if p1 is not None else None,
            }
    return {"five_objectives_blind_test": summary_5, "paired_comparisons": comps}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-test", action="store_true", required=True)
    ap.add_argument("--coverage-dir", required=True)
    ap.add_argument("--main-eval-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cov_dir = Path(args.coverage_dir).resolve()
    main_dir = Path(args.main_eval_dir).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    splits_data = load_splits(SPLITS_PATH)
    cov_sum = json.loads((cov_dir / "summary.json").read_text(encoding="utf-8"))
    test_bscans = json.loads((cov_dir / "test_base_scans.json").read_text(encoding="utf-8"))["queries"]
    test_preagg = json.loads((cov_dir / "test_preagg_mask.json").read_text(encoding="utf-8"))["gpu_preagg_allowed"]
    elig_qids = list(cov_sum["cohorts"]["joint_injection_eligible"])
    q_meta = {r["query_id"]: r for r in cov_sum["queries"]}
    for qk in elig_qids:
        b, qn = qk.split(":")
        assert assert_allowed(splits_data, b, qn, allow_test=True) == "test"

    cpu_digests = {}
    for line in (cov_dir / "cpu_reference.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            cpu_digests[f"{r['query']['bench']}:{int(r['query']['id'])}"] = (int(r["result"]["n"]), int(r["result"]["hash"]))

    main_recs = {}
    for line in (main_dir / "records.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            main_recs[(r["query_id"], r["arm"])] = r
    main_plans = {}
    for line in (main_dir / "explain_plans.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            main_plans[(r["query_id"], r["arm"])] = r["plan"]

    env = load_env(ROOT / "configs" / "local.yaml")
    hw = load_hardware_config(HW_PATH)
    cat = load_catalog_stats(CATALOG_PATH)
    cap = json.loads(CAP_MASK_PATH.read_text(encoding="utf-8"))
    cm, est_s8, _ = load_stage9_models(HW_PATH, RESIDUAL_PATH, CARD_S8_PATH)

    print("Running Ablation 1 (Peak VRAM & Pinned Multipass)...", flush=True)
    a1 = ablation_1_peak_vram_and_multipass(hw, est_s8, cat, cap, test_bscans, test_preagg, q_meta)

    print("Running Ablation 2 (Data-Device Duality)...", flush=True)
    a2 = ablation_2_data_device_duality(cm, est_s8, cat, cap, test_bscans, test_preagg, q_meta)

    print("Running Ablation 3 (Live Concurrency Interference N=1,2,4,8)...", flush=True)
    a3 = ablation_3_concurrency_interference(env, hw)

    print("Running Ablation 4 (Fusion Accounting)...", flush=True)
    a4 = ablation_4_fusion_accounting(cm, est_s8, cat, cap, test_bscans, test_preagg, q_meta, main_plans, main_recs)

    print("Running Ablation 5 (White-Box vs Grey-Box Residual on Blind Test Plans)...", flush=True)
    a5 = ablation_5_whitebox_vs_greybox_on_test(hw, cm, est_s8, cat, cap, test_bscans, test_preagg, q_meta, main_plans, main_recs)

    print("Running Ablation 6 (All 5 Stage 10 Objectives on Blind Test)...", flush=True)
    a6 = ablation_6_direction_objectives_on_test(env, cm, cat, cap, test_bscans, test_preagg, q_meta, elig_qids, cpu_digests, main_recs)

    payload = {
        "schema": "ggqo.stage11.ablations.v1",
        "wall_clock_s": round(time.perf_counter() - t0, 2),
        "ablation_1_peak_vram_multipass": a1,
        "ablation_2_data_device_duality": a2,
        "ablation_3_concurrency_interference": a3,
        "ablation_4_fusion_accounting": a4,
        "ablation_5_whitebox_vs_greybox": a5,
        "ablation_6_direction_objectives_blind_test": a6,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE Stage 11 Ablations in {payload['wall_clock_s']:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
