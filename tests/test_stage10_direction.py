# -*- coding: utf-8 -*-
"""阶段 10 方向保真训练模块单元测试（冻结模型零修改、二阶梯度、UCB 门控、四目标与数据隔离）。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from ggqo.costmodel import load_catalog_stats
from ggqo.direction import (
    TRAINING_OBJECTIVES,
    alpha_sensitivity_analysis,
    assert_no_test_split,
    assert_train_splits_only,
    classify_perturbation_block,
    compute_paired_direction_stats,
    compute_stage10_objective_loss,
    continuous_block_directional_derivs,
    deserialize_discrete_plan,
    evaluate_direction_metrics,
    evaluate_discrete_plan_diff,
    generate_grouped_perturbations,
    score_perturbation_uncertainty,
    select_active_subset,
    serialize_discrete_plan,
    soft_interpolation_reference_gradient,
)
from ggqo.estimator import evaluate_discrete_plan
from ggqo.representation import build_query_graph_from_file, encode_explain_plan
from ggqo.search import load_stage9_models

ROOT = Path(__file__).resolve().parent.parent
EVAL_PATH = ROOT / "configs" / "stage5_evaluation.json"
CAP_MASK_PATH = ROOT / "results" / "stage5" / "frozen" / "capability-mask.json"
CATALOG_PATH = ROOT / "configs" / "catalog_stats.json"
HW_PATH = ROOT / "configs" / "hardware_config.json"
RESIDUAL_PATH = ROOT / "configs" / "stage6_residual.pt"
CARD_PATH = ROOT / "configs" / "stage8_cardinality.pt"
BASE_SCANS_PATH = ROOT / "configs" / "stage8_base_scans.json"
CPU_REF_PATH = ROOT / "results" / "stage5" / "frozen" / "cpu-reference.jsonl"


def _load_dev_fixture(qid: str = "job:60"):
    cost_model, est, _ = load_stage9_models(HW_PATH, RESIDUAL_PATH, CARD_PATH)
    cat = load_catalog_stats(CATALOG_PATH)
    cap = json.loads(CAP_MASK_PATH.read_text(encoding="utf-8"))
    bscans = json.loads(BASE_SCANS_PATH.read_text(encoding="utf-8"))["queries"]
    ev = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    assert ev["queries"][qid]["split"] == "dev"
    bench, qnum = qid.split(":")
    sc = bscans[qid]
    g = build_query_graph_from_file(
        ROOT / ev["queries"][qid]["sql"],
        bench=bench,
        query_id=qnum,
        catalog_stats=cat,
        scan_rows={a: v["plan_rows"] for a, v in sc.items()},
        scan_widths={a: v["width"] for a, v in sc.items()},
        capability_mask=cap,
    )
    cpu_plan = None
    for line in CPU_REF_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if f"{r['query']['bench']}:{int(r['query']['id'])}" == qid:
            cpu_plan = r["actual"]["plan"]
            break
    assert cpu_plan is not None
    dplan = encode_explain_plan(g, cpu_plan)
    return g, dplan, cost_model, est


def test_split_isolation_guards():
    assert_train_splits_only(["dev", "cal"], context="ok")
    with pytest.raises(RuntimeError):
        assert_no_test_split(["dev", "test"], context="leak_test")
    with pytest.raises(RuntimeError):
        assert_train_splits_only(["dev", "val"], context="leak_val")


def test_discrete_plan_roundtrip_and_diff_eval_parity():
    g, dplan, cost_model, est = _load_dev_fixture("job:60")
    payload = serialize_discrete_plan(dplan)
    rebuilt = deserialize_discrete_plan(g, payload)
    assert rebuilt.legal
    assert rebuilt.to_device_map() == dplan.to_device_map()

    # 无梯度快速离散求值与可微离散求值数值严格一致
    fast_res = evaluate_discrete_plan(g, dplan, est, cost_model, use_residual=True)
    for p in est.parameters():
        p.requires_grad_(True)
    diff_res = evaluate_discrete_plan_diff(g, rebuilt, est, cost_model, use_residual=True)
    diff_ms = float(diff_res["total_ms"].item())
    rel_err = abs(diff_ms - fast_res["total_ms"]) / max(fast_res["total_ms"], 1.0)
    assert rel_err < 1e-4, f"diff={diff_ms}, fast={fast_res['total_ms']}, rel={rel_err}"

    # 验证 ∂T̂/∂θ 有限且非零
    diff_res["log_total_ms"].backward()
    grad_norm = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in est.parameters() if p.grad is not None))
    assert math.isfinite(grad_norm) and grad_norm > 0.0


def test_ucb_indeterminacy_and_soft_interpolation_alpha():
    # 明显信号 -> determinate=True
    s_det = compute_paired_direction_stats([100.0, 102.0, 99.0], [260.0, 255.0, 265.0], step_size=1.0)
    assert s_det["determinate"] is True
    assert s_det["dir_deriv"] > 0.8

    # 噪声主导微弱差 -> determinate=False
    s_indet = compute_paired_direction_stats([100.0, 115.0, 95.0], [102.0, 108.0, 99.0], step_size=1.0)
    assert s_indet["determinate"] is False

    # 单侧超时 -> determinate=True，双侧超时 -> determinate=False
    s_one_to = compute_paired_direction_stats([200.0, 210.0, 205.0], [12000.0, 12000.0, 12000.0], pert_timed_out=True)
    assert s_one_to["determinate"] is True and s_one_to["censored"] is True
    s_both_to = compute_paired_direction_stats(
        [12000.0, 12000.0, 12000.0], [12000.0, 12000.0, 12000.0],
        anchor_timed_out=True, pert_timed_out=True,
    )
    assert s_both_to["determinate"] is False

    # §7.3 解法一软插值延拓梯度与有限差分一致性
    anc = torch.tensor([0.5, 0.5])
    nbs = torch.tensor([[0.65, 0.5], [0.35, 0.5], [0.5, 0.65], [0.5, 0.35]])
    c_anc = 2.0
    c_nb = torch.tensor([2.3, 1.7, 1.85, 2.15])
    g_a = soft_interpolation_reference_gradient(anc, torch.cat([anc.unsqueeze(0), nbs]), torch.tensor([c_anc, *c_nb.tolist()]), alpha=0.1)
    assert g_a[0] > 0 and g_a[1] < 0
    curve = alpha_sensitivity_analysis(anc, nbs, c_anc, c_nb)
    assert curve[0]["projected_cosine"] > 0.99


def test_grouped_perturbations_four_objectives_and_active_sampling():
    g, dplan, cost_model, est = _load_dev_fixture("tpch:5")
    grouped = generate_grouped_perturbations(g, dplan, respect_cache_mask=True, require_device_map=True)
    assert classify_perturbation_block("workers->2", "parallel_flip") is None
    assert len(grouped["device"]) > 0
    assert len(grouped["algo_dir"]) > 0
    assert len(grouped["structure"]) > 0

    # 构造合成实测锚点包（包含 determinate 与 indeterminate 混合）
    perts = []
    for blk in ("device", "algo_dir", "structure"):
        for idx, nb in enumerate(grouped[blk][:2]):
            delta_log = 0.45 if idx == 0 else -0.35
            det = not (blk == "device" and idx == 1)
            perts.append({
                "block": blk,
                "name": nb["name"],
                "plan": nb["plan"],
                "step_size": nb["step_size"],
                "delta_vec": nb["delta_vec"],
                "pert_med_ms": 200.0 * math.exp(delta_log),
                "delta_log": delta_log,
                "dir_deriv": delta_log / nb["step_size"],
                "determinate": det,
            })

    anchors = [{
        "query_id": "tpch:5",
        "graph": g,
        "anchor_plan": dplan,
        "anchor_med_ms": 200.0,
        "perturbations": perts,
    }]

    # 二阶连续梯度验证
    for p in est.parameters():
        p.requires_grad_(True)
    est.train()
    dev_perts = [p for p in perts if p["block"] == "device"]
    cont_d = continuous_block_directional_derivs(g, dplan, dev_perts, est, cost_model, block="device")
    assert cont_d is not None and cont_d.shape == (len(dev_perts),)
    assert torch.isfinite(cont_d).all()

    # 四类训练目标均产生有限损失与非零估计器梯度
    for obj in TRAINING_OBJECTIVES:
        est.zero_grad()
        # 构造占位 qerr_loss 保持与训练脚本一致的张量接口
        memo = est.predict_join_node(g, dplan.root)
        root_k = tuple(sorted(dplan.root.aliases))
        qerr = (memo[root_k]["log_rows"] - 6.0).pow(2)
        loss, metrics = compute_stage10_objective_loss(
            obj, est, cost_model, qerr_loss=qerr, anchors=anchors,
        )
        assert torch.isfinite(loss), f"{obj} non-finite loss"
        loss.backward()
        gnorm = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in est.parameters() if p.grad is not None))
        assert math.isfinite(gnorm) and gnorm > 0.0, f"{obj} zero/invalid grad"
        assert "total_loss" in metrics

    # 评估指标与无标签主动采样
    ev_m = evaluate_direction_metrics(est, cost_model, anchors)
    assert ev_m["sign_total"] > 0 and ev_m["overall_cosine"]["n"] > 0
    scored = score_perturbation_uncertainty(est, cost_model, anchors, n_mc=4, seed=42)
    assert len(scored) == len(perts)
    sub_act = select_active_subset(anchors, budget_pairs=3, mode="active_grad_var", scored_items=scored)
    sub_rnd = select_active_subset(anchors, budget_pairs=3, mode="random", seed=42)
    assert sum(len(a["perturbations"]) for a in sub_act) == 3
    assert sum(len(a["perturbations"]) for a in sub_rnd) == 3
