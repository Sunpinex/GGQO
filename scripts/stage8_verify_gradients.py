#!/usr/bin/env python3
"""阶段 8 步骤 8.4：全链路可微桥接与梯度分解验收（29 条锁定强制注入查询）。

核验《实验设计》§5.6 与 §11.3 阶段 8 第 5 项：
1. 固定估计器与阶段 6 代价模型参数，检查全部 29 条查询上所有连续变量梯度 100% 有限；
2. 精确分离“直接代价梯度（固定基数）”与“经基数估计器反传的间接梯度”；
3. 在全部含环连接图上验证 ∂log(1+ĉ)/∂s_e 与经估计器传入代价的梯度均严格非零；
4. 验证 hard=True 离散复核（显存边界 + 能力掩码）100% 合法。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.costmodel import GreyBoxHeteroCostModel, load_catalog_stats, load_hardware_config  # noqa: E402
from ggqo.estimator import (  # noqa: E402
    DiffCardinalityEstimator,
    decompose_plan_gradients,
    evaluate_continuous_plan,
)
from ggqo.representation import (  # noqa: E402
    ContinuousPlanState,
    build_query_graph_from_file,
    spanning_tree_count,
)

EVAL_PATH = ROOT / "configs" / "stage5_evaluation.json"
CAP_MASK_PATH = ROOT / "results" / "stage5" / "frozen" / "capability-mask.json"
CATALOG_PATH = ROOT / "configs" / "catalog_stats.json"
HW_PATH = ROOT / "configs" / "hardware_config.json"
RESIDUAL_CKPT_PATH = ROOT / "configs" / "stage6_residual.pt"
BASE_SCANS_PATH = ROOT / "configs" / "stage8_base_scans.json"
CARD_CKPT_PATH = ROOT / "configs" / "stage8_cardinality.pt"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output directory under results_local/stage8/")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ev = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    cap = json.loads(CAP_MASK_PATH.read_text(encoding="utf-8"))
    cat = load_catalog_stats(CATALOG_PATH)
    base_scans = json.loads(BASE_SCANS_PATH.read_text(encoding="utf-8"))["queries"]

    hw = load_hardware_config(HW_PATH)
    cost_model = GreyBoxHeteroCostModel(hw, use_residual=True)
    res_ckpt = torch.load(RESIDUAL_CKPT_PATH, map_location="cpu", weights_only=False)
    cost_model.load_state_dict(res_ckpt["state_dict"])
    cost_model.eval()
    estimator, est_meta = DiffCardinalityEstimator.load_checkpoint(CARD_CKPT_PATH)
    estimator.eval()

    q29 = ev["cohorts"]["stage9_stage11_forced_injection"]
    rows: list[dict[str, Any]] = []
    n_finite = 0
    n_hard_legal = 0
    n_cyclic = 0
    n_cyclic_nonzero_card_grad = 0
    n_cyclic_nonzero_est_cost_grad = 0

    for qk in q29:
        info = ev["queries"][qk]
        bench, qid = qk.split(":")
        sc = base_scans.get(qk, {})
        g = build_query_graph_from_file(
            ROOT / info["sql"],
            bench=bench,
            query_id=qid,
            catalog_stats=cat,
            scan_rows={a: v["plan_rows"] for a, v in sc.items()},
            scan_widths={a: v["width"] for a, v in sc.items()},
            capability_mask=cap,
        )
        state = ContinuousPlanState(g)
        # 给非平凡连续初值避免恰好落在梯度对称零点
        with torch.no_grad():
            if state.m > 0:
                state.edge_logits.copy_(torch.linspace(-0.3, 0.3, state.m))
            state.scan_device_logits.fill_(0.2)
            if state.n_joins > 0:
                state.join_device_logits.fill_(0.15)
                state.join_direction_logits.fill_(-0.2)
                state.fusion_logits.fill_(0.5)
            state.parallel_logits.copy_(torch.tensor([0.1, -0.1]))

        dec = decompose_plan_gradients(g, state, estimator, cost_model, temperature=1.0)
        hard_res = evaluate_continuous_plan(g, state, estimator, cost_model, temperature=1.0, hard=True)

        is_cyclic = len(g.predicates) > max(0, g.n - 1)
        if dec["all_finite"]:
            n_finite += 1
        if hard_res["discrete_plan"].legal and hard_res["discrete_memory_check"]["safe"]:
            n_hard_legal += 1
        if is_cyclic:
            n_cyclic += 1
            if dec["card_wrt_edge_l2"] > 1e-8:
                n_cyclic_nonzero_card_grad += 1
            if dec["edge_via_estimator_l2"] > 1e-8:
                n_cyclic_nonzero_est_cost_grad += 1

        row = {
            "query_id": qk,
            "split": info["split"],
            "n_relations": g.n,
            "n_edges": len(g.predicates),
            "spanning_trees": spanning_tree_count(g),
            "is_cyclic": is_cyclic,
            "total_ms": dec["total_ms"],
            "root_pred_rows": dec["root_pred_rows"],
            "all_finite": dec["all_finite"],
            "card_wrt_edge_l2": dec["card_wrt_edge_l2"],
            "edge_direct_l2": dec["edge_direct_l2"],
            "edge_via_estimator_l2": dec["edge_via_estimator_l2"],
            "scan_dev_direct_l2": dec["breakdown"]["scan_device_logits"]["direct_l2"],
            "join_dev_direct_l2": dec["breakdown"]["join_device_logits"]["direct_l2"],
            "join_dir_direct_l2": dec["breakdown"]["join_direction_logits"]["direct_l2"],
            "parallel_direct_l2": dec["breakdown"]["parallel_logits"]["direct_l2"],
            "hard_legal": hard_res["discrete_plan"].legal,
            "hard_memory_safe": hard_res["discrete_memory_check"]["safe"],
            "hard_peak_vram_mib": float(hard_res["peak_vram_mib"].item()),
            "hard_white_ms": float(hard_res["white_ms"].item()),
            "hard_total_ms": float(hard_res["total_ms"].item()),
            "hard_residual_delta": float(hard_res["residual_delta"].item()),
        }
        rows.append(row)

    n_residual_active = sum(
        1 for r in rows if abs(r["hard_residual_delta"]) > 1e-6 and abs(r["hard_residual_delta"]) <= 0.300001
    )
    summary = {
        "schema": "ggqo.stage8.gradient-verify.v2",
        "total_queries": len(q29),
        "all_finite_count": n_finite,
        "hard_legal_and_memory_safe_count": n_hard_legal,
        "residual_active_bounded_count": n_residual_active,
        "cyclic_queries": n_cyclic,
        "cyclic_nonzero_card_grad": n_cyclic_nonzero_card_grad,
        "cyclic_nonzero_est_cost_grad": n_cyclic_nonzero_est_cost_grad,
        "estimator_params": est_meta.get("n_params"),
        "rows": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Stage 8 Step 8.4 Gradient Verification across {len(q29)} queries:")
    print(f"  All finite gradients            : {n_finite}/{len(q29)}")
    print(f"  Hard discrete legal & VRAM safe : {n_hard_legal}/{len(q29)}")
    print(f"  Residual MLP active & bounded   : {n_residual_active}/{len(q29)}")
    print(f"  Cyclic queries (m > n-1)        : {n_cyclic}")
    print(f"  Cyclic ||d log(1+c)/ds_e|| > 0  : {n_cyclic_nonzero_card_grad}/{n_cyclic}")
    print(f"  Cyclic ||dT/dc * dc/ds_e|| > 0  : {n_cyclic_nonzero_est_cost_grad}/{n_cyclic}")
    print("\nRepresentative queries (direct vs via-estimator gradient norms):")
    for r in rows:
        if r["query_id"] in ("tpch:1", "tpch:5", "tpcds:17", "tpcds:62", "job:12", "job:66", "job:78"):
            print(
                f"  {r['query_id']:10s} (n={r['n_relations']},m={r['n_edges']:2d},cyc={str(r['is_cyclic']):5s}) "
                f"hard_T={r['hard_total_ms']:7.1f}ms (white={r['hard_white_ms']:7.1f}ms, d={r['hard_residual_delta']:+.3f}) | "
                f"edge_via_est={r['edge_via_estimator_l2']:.3e} "
                f"scan_q={r['scan_dev_direct_l2']:.2e} join_q={r['join_dev_direct_l2']:.2e}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
