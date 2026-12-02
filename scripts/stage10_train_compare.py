#!/usr/bin/env python3
"""阶段 10 步骤 10.3 & 10.6：同数据、同初始化、配对 3 种子四类训练目标公平对照与主动采样效率评测。

严格公平规则（对应《实验设计》§7.2–§7.4、§9.5、§11.3 阶段 10 第 4–6 步）：
1. 强制隔离 val 与 test：训练、交叉验证与超参检查仅使用 dev + cal 与步骤 10.2 在 dev 采集的
   配对实测记录；val 仅在全部模型冻结后作只读离线 Q-Error 汇报，绝不参与任何训练或选参；
   43 条 test 全程零接触。
2. 四类训练目标（q_error / cost_value / naive_decision / direction_fidelity）共享：
   - 完全相同的初始权重（阶段 8 冻结 configs/stage8_cardinality.pt）与架构（2,049 参数）；
   - 完全相同的原始执行记录集合（Stage 8 dev+cal 树 + Stage 10 dev 实跑锚点/扰动树）；
   - 完全相同的优化器（AdamW + CosineAnnealingLR）、迭代轮数与配对随机种子（42, 43, 44）。
3. 报告内容：
   - dev 3 折按查询严格隔离交叉验证（留出查询上的分块方向余弦、符号一致率、Top-1 遗憾度与 Q-Error）；
   - 真实 dev 查询上的值误差-方向余弦相关性统计与 §7.3 真实查询 α-敏感性；
   - 全量 dev+cal 配对 3 种子终版模型权重（供步骤 10.4 固定搜索器端到端实机评测）；
   - 主动采样（后验梯度方差 + 边界邻近度）vs 固定随机采样在 25%/50%/75%/100% 预算下的标签效率曲线。
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ggqo.costmodel import load_catalog_stats  # noqa: E402
from ggqo.direction import (  # noqa: E402
    TRAINING_OBJECTIVES,
    _plan_block_coords,
    alpha_sensitivity_analysis,
    assert_train_splits_only,
    compute_stage10_objective_loss,
    deserialize_discrete_plan,
    evaluate_direction_metrics,
    score_perturbation_uncertainty,
    select_active_subset,
)
from ggqo.estimator import DiffCardinalityEstimator  # noqa: E402
from ggqo.representation import (  # noqa: E402
    QueryGraph,
    build_query_graph_from_file,
    load_column_stats,
)
from ggqo.search import load_stage9_models  # noqa: E402
from stage8_train_estimator import (  # noqa: E402
    _compile_batched_trees,
    _forward_batched_trees,
    build_tree_dataset,
    evaluate_dataset,
)

EVAL_PATH = ROOT / "configs" / "stage5_evaluation.json"
CAP_MASK_PATH = ROOT / "results" / "stage5" / "frozen" / "capability-mask.json"
CATALOG_PATH = ROOT / "configs" / "catalog_stats.json"
COL_STATS_PATH = ROOT / "configs" / "stage8_column_stats.json"
HW_PATH = ROOT / "configs" / "hardware_config.json"
RESIDUAL_PATH = ROOT / "configs" / "stage6_residual.pt"
CARD_PATH = ROOT / "configs" / "stage8_cardinality.pt"
BASE_SCANS_PATH = ROOT / "configs" / "stage8_base_scans.json"
CPU_REF_PATH = ROOT / "results" / "stage5" / "frozen" / "cpu-reference.jsonl"
CAL_TREES_PATH = ROOT / "results_local" / "stage8" / "cal-cpu-trees.jsonl"


def _load_query_graphs(
    qids: list[str],
    ev: dict[str, Any],
    catalog_stats: dict[str, Any],
    cap_mask: dict[str, Any],
    bscans: dict[str, Any],
) -> dict[str, QueryGraph]:
    graphs: dict[str, QueryGraph] = {}
    for qk in sorted(set(qids)):
        bench, qnum = qk.split(":")
        sc = bscans[qk]
        graphs[qk] = build_query_graph_from_file(
            ROOT / ev["queries"][qk]["sql"],
            bench=bench,
            query_id=qnum,
            catalog_stats=catalog_stats,
            scan_rows={a: v["plan_rows"] for a, v in sc.items()},
            scan_widths={a: v["width"] for a, v in sc.items()},
            capability_mask=cap_mask,
        )
    return graphs


def _load_direction_anchors(
    dir_file: Path,
    graphs: dict[str, QueryGraph],
) -> list[dict[str, Any]]:
    anchors: list[dict[str, Any]] = []
    splits_seen: set[str] = set()
    for line in dir_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        splits_seen.add(str(rec.get("split", "")))
        qk = rec["query_id"]
        g = graphs[qk]
        a_plan = deserialize_discrete_plan(g, rec["anchor_plan"])
        perts: list[dict[str, Any]] = []
        for p in rec["perturbations"]:
            p_plan = deserialize_discrete_plan(g, p["plan"])
            perts.append({
                "block": p["block"],
                "name": p["name"],
                "plan": p_plan,
                "step_size": float(p["step_size"]),
                "delta_vec": list(p["delta_vec"]),
                "pert_med_ms": float(p["pert_med_ms"]),
                "delta_log": float(p["delta_log"]),
                "dir_deriv": float(p["dir_deriv"]),
                "determinate": bool(p["determinate"]),
                "censored": bool(p.get("censored", False)),
            })
        anchors.append({
            "anchor_id": rec["anchor_id"],
            "query_id": qk,
            "split": rec["split"],
            "workers": int(rec["workers"]),
            "graph": g,
            "anchor_plan": a_plan,
            "anchor_med_ms": float(rec["anchor_med_ms"]),
            "perturbations": perts,
        })
    assert_train_splits_only(splits_seen, context=f"paired_directions:{dir_file}")
    return anchors


def _load_collected_card_items(
    cards_file: Path,
    graphs: dict[str, QueryGraph],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    splits_seen: set[str] = set()
    for line in cards_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        splits_seen.add(str(rec.get("split", "")))
        qk = rec["query_id"]
        g = graphs[qk]
        dplan = deserialize_discrete_plan(g, rec["plan"])
        jlabels = {
            tuple(k.split(",")): {
                "actual_rows": float(v["actual_rows"]),
                "plan_rows": float(v["plan_rows"]),
            }
            for k, v in rec["join_cards"].items()
        }
        if not jlabels:
            continue
        items.append({
            "qid": qk,
            "bench": g.bench,
            "split": rec["split"],
            "graph": g,
            "root": dplan.root,
            "labels": jlabels,
            "source": rec.get("source", "stage10"),
        })
    assert_train_splits_only(splits_seen, context=f"collected_card_trees:{cards_file}")
    return items


def train_one_objective(
    objective: str,
    base_state_dict: dict[str, torch.Tensor],
    base_card_items: list[dict[str, Any]],
    new_card_items: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
    cost_model: Any,
    *,
    hidden_dim: int = 32,
    epochs: int = 45,
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
    w_qerr_reg: float = 0.50,
    w_cont_grad: float = 0.0,
    lambda_mag: float = 0.15,
    tau_decision: float = 0.25,
    seed: int = 42,
) -> tuple[DiffCardinalityEstimator, dict[str, Any]]:
    """从同一阶段 8 冻结权重出发，以固定预算训练指定目标的估计器。

    基础 dev+cal 树与阶段 10 新采 dev 树采用 0.65 / 0.35 等来源加权合并为共享 qerr_loss，
    确保四类目标完全共享相同执行记录，同时防止新采高频模板查询稀释基础跨基准校准。
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DiffCardinalityEstimator(hidden_dim=hidden_dim, dropout=0.05)
    model.load_state_dict(copy.deepcopy(base_state_dict))
    for p in model.parameters():
        p.requires_grad_(True)

    compiled_base = _compile_batched_trees(base_card_items)
    compiled_new = _compile_batched_trees(new_card_items) if new_card_items else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    history: list[dict[str, float]] = []
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        p_b, t_b, _ = _forward_batched_trees(model, compiled_base)
        loss_b = F.smooth_l1_loss(p_b, t_b, beta=0.5)
        if compiled_new is not None:
            p_n, t_n, _ = _forward_batched_trees(model, compiled_new)
            loss_n = F.smooth_l1_loss(p_n, t_n, beta=0.5)
            qerr_loss = 0.65 * loss_b + 0.35 * loss_n
        else:
            qerr_loss = loss_b

        loss, metrics = compute_stage10_objective_loss(
            objective,
            model,
            cost_model,
            qerr_loss=qerr_loss,
            anchors=anchors,
            use_residual=True,
            lambda_mag=lambda_mag,
            w_qerr_reg=w_qerr_reg,
            w_cont_grad=w_cont_grad,
            tau_decision=tau_decision,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if ep in (0, epochs // 2, epochs - 1):
            history.append({"epoch": float(ep), **metrics})

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    train_s = time.perf_counter() - t0
    return model, {"train_wall_s": round(train_s, 3), "history": history}


def _make_dev_folds(anchor_qids: list[str], k_folds: int = 3) -> list[set[str]]:
    """按查询家族确定性划分 dev 内 3 折（同家族如 job:60–65 按轮询均匀分配但整条查询绝不跨折）。"""
    ordered = sorted(set(anchor_qids))
    folds: list[set[str]] = [set() for _ in range(k_folds)]
    for i, q in enumerate(ordered):
        folds[i % k_folds].add(q)
    return folds


def _real_alpha_sensitivity(anchors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """在真实 dev 锚点上检验 §7.3 解法一（软插值延拓）随 α 变化相对解法二的一致性。"""
    out: list[dict[str, Any]] = []
    for anc in anchors:
        g = anc["graph"]
        for blk in ("device", "algo_dir"):
            b_perts = [p for p in anc["perturbations"] if p["block"] == blk and p["determinate"]]
            if len(b_perts) < 2:
                continue
            c0 = torch.tensor(_plan_block_coords(g, anc["anchor_plan"], blk), dtype=torch.float32)
            c_nbs = torch.stack([
                torch.tensor(_plan_block_coords(g, p["plan"], blk), dtype=torch.float32)
                for p in b_perts
            ])
            a_cost = math.log1p(max(0.0, float(anc["anchor_med_ms"])))
            nb_costs = torch.tensor([math.log1p(max(0.0, float(p["pert_med_ms"]))) for p in b_perts], dtype=torch.float32)
            curve = alpha_sensitivity_analysis(c0, c_nbs, a_cost, nb_costs)
            out.append({
                "anchor_id": anc["anchor_id"],
                "block": blk,
                "n_dirs": len(b_perts),
                "curve": curve,
            })
            if len(out) >= 4:
                return out
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--directions-dir", required=True, help="Directory from stage10_collect_directions.py")
    ap.add_argument("--out", required=True, help="Output directory under results_local/stage10/")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=2e-2)
    ap.add_argument("--w-qerr-reg", type=float, default=0.50)
    ap.add_argument("--w-cont-grad", type=float, default=0.0)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--skip-active-sampling", action="store_true")
    args = ap.parse_args()

    dir_root = Path(args.directions_dir).resolve()
    out_dir = Path(args.out).resolve()
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    catalog_stats = load_catalog_stats(CATALOG_PATH)
    column_stats = load_column_stats(COL_STATS_PATH)
    cap_mask = json.loads(CAP_MASK_PATH.read_text(encoding="utf-8"))
    bscans = json.loads(BASE_SCANS_PATH.read_text(encoding="utf-8"))["queries"]
    ev = json.loads(EVAL_PATH.read_text(encoding="utf-8"))

    cost_model, base_est, base_meta = load_stage9_models(HW_PATH, RESIDUAL_PATH, CARD_PATH)
    base_sd = {k: v.detach().clone() for k, v in base_est.state_dict().items()}

    # 1. 加载 Stage 8 基础 dev+cal 树及只读 val 留出树（严格禁止 val 进入训练）
    cpu_recs = [json.loads(l) for l in CPU_REF_PATH.open(encoding="utf-8") if l.strip()]
    cal_recs = [json.loads(l) for l in CAL_TREES_PATH.open(encoding="utf-8") if l.strip()] if CAL_TREES_PATH.exists() else []
    base_ds = build_tree_dataset(cpu_recs + cal_recs, bscans, catalog_stats, column_stats, cap_mask)
    base_dev_cal = [x for x in base_ds if x["split"] in ("dev", "cal")]
    val_card_items = [x for x in base_ds if x["split"] == "val"]
    assert_train_splits_only([x["split"] for x in base_dev_cal], context="base_dev_cal")

    # 2. 加载步骤 10.2 dev 配对方向标签与实跑基数树
    dir_summary = json.loads((dir_root / "summary.json").read_text(encoding="utf-8"))
    assert dir_summary["val_queries_touched"] == 0 and dir_summary["test_queries_touched"] == 0
    raw_dir_qids = [json.loads(l)["query_id"] for l in (dir_root / "paired_directions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    graphs = _load_query_graphs(raw_dir_qids, ev, catalog_stats, cap_mask, bscans)
    all_anchors = _load_direction_anchors(dir_root / "paired_directions.jsonl", graphs)
    stage10_card_items = _load_collected_card_items(dir_root / "collected_card_trees.jsonl", graphs)

    print(
        f"Loaded shared dev corpus: base(dev+cal)={len(base_dev_cal)} trees, "
        f"stage10_dev={len(stage10_card_items)} trees, anchors={len(all_anchors)} "
        f"({sum(len(a['perturbations']) for a in all_anchors)} pairs); "
        f"read-only val={len(val_card_items)} trees (0 test)",
        flush=True,
    )

    # Stage 8 冻结起点在 dev 方向集与只读 val 上的基线指标
    stage8_dir_eval = evaluate_direction_metrics(base_est, cost_model, all_anchors)
    stage8_val_qerr = evaluate_dataset(base_est, val_card_items)
    real_alpha_sens = _real_alpha_sensitivity(all_anchors)
    print(
        f"Stage8 frozen baseline on dev directions: cos_med={stage8_dir_eval['overall_cosine'].get('median')}, "
        f"sign={stage8_dir_eval['sign_agreement']}, top1_regret_mean={stage8_dir_eval['candidate_top1_regret'].get('mean')}, "
        f"spearman(val_err, dir_cos)={stage8_dir_eval['spearman_val_err_vs_dir_cos']}",
        flush=True,
    )

    # 3. dev 内 3 折按查询隔离交叉验证（评估四类目标在未见 dev 查询上的泛化方向质量）
    folds = _make_dev_folds([a["query_id"] for a in all_anchors], k_folds=3)
    cv_results: dict[str, dict[str, Any]] = {}
    print("\n=== Step 10.3A: 3-Fold Query-Isolated CV strictly inside DEV ===", flush=True)
    for obj in TRAINING_OBJECTIVES:
        fold_metrics: list[dict[str, Any]] = []
        for fi, holdout_qids in enumerate(folds):
            tr_anchors = [a for a in all_anchors if a["query_id"] not in holdout_qids]
            ho_anchors = [a for a in all_anchors if a["query_id"] in holdout_qids]
            tr_base = [c for c in base_dev_cal if c["qid"] not in holdout_qids]
            tr_new = [c for c in stage10_card_items if c["qid"] not in holdout_qids]
            ho_cards = [c for c in (base_dev_cal + stage10_card_items) if c["qid"] in holdout_qids]

            m_f, info_f = train_one_objective(
                obj, base_sd, tr_base, tr_new, tr_anchors, cost_model,
                hidden_dim=base_est.hidden_dim,
                epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
                w_qerr_reg=args.w_qerr_reg, w_cont_grad=args.w_cont_grad,
                seed=seeds[0] + fi,
            )
            dm = evaluate_direction_metrics(m_f, cost_model, ho_anchors)
            qm = evaluate_dataset(m_f, ho_cards) if ho_cards else None
            fold_metrics.append({
                "fold": fi,
                "holdout_queries": sorted(holdout_qids),
                "train_wall_s": info_f["train_wall_s"],
                "direction": dm,
                "card_log_mae": round(qm["model"]["log_mae"], 4) if qm else None,
                "card_med_qerr": round(qm["model"]["median"], 4) if qm else None,
            })

        cos_means = [f["direction"]["overall_cosine"]["mean"] for f in fold_metrics if f["direction"]["overall_cosine"].get("n", 0) > 0]
        cos_meds = [f["direction"]["overall_cosine"]["median"] for f in fold_metrics if f["direction"]["overall_cosine"].get("n", 0) > 0]
        signs = [f["direction"]["sign_agreement"] for f in fold_metrics if f["direction"]["sign_agreement"] is not None]
        regs = [f["direction"]["candidate_top1_regret"]["mean"] for f in fold_metrics if f["direction"]["candidate_top1_regret"].get("n", 0) > 0]
        cmaes = [f["card_log_mae"] for f in fold_metrics if f["card_log_mae"] is not None]
        cv_results[obj] = {
            "cv_mean_cosine": round(float(statistics.mean(cos_means)), 4) if cos_means else None,
            "cv_median_cosine": round(float(statistics.mean(cos_meds)), 4) if cos_meds else None,
            "cv_sign_agreement": round(float(statistics.mean(signs)), 4) if signs else None,
            "cv_mean_top1_regret": round(float(statistics.mean(regs)), 4) if regs else None,
            "cv_card_log_mae": round(float(statistics.mean(cmaes)), 4) if cmaes else None,
            "folds": fold_metrics,
        }
        print(
            f"  {obj:20s}: cos_mean={cv_results[obj]['cv_mean_cosine']:+.4f}, "
            f"cos_med={cv_results[obj]['cv_median_cosine']:+.4f}, "
            f"sign={cv_results[obj]['cv_sign_agreement']:.4f}, "
            f"top1_regret={cv_results[obj]['cv_mean_top1_regret']:.4f}, "
            f"card_log_mae={cv_results[obj]['cv_card_log_mae']:.4f}",
            flush=True,
        )

    # 4. 全量共享 dev+cal 训练集上按配对 3 种子训练最终四类估计器（保存全部权重，只读汇报 val Q-Error）
    final_models_summary: dict[str, Any] = {}
    print("\n=== Step 10.3B: Final 4-Objective Paired 3-Seed Training (Full DEV+CAL) ===", flush=True)
    for obj in TRAINING_OBJECTIVES:
        seed_runs: list[dict[str, Any]] = []
        for s in seeds:
            m_s, info_s = train_one_objective(
                obj, base_sd, base_dev_cal, stage10_card_items, all_anchors, cost_model,
                hidden_dim=base_est.hidden_dim,
                epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
                w_qerr_reg=args.w_qerr_reg, w_cont_grad=args.w_cont_grad,
                seed=s,
            )
            dm_dev = evaluate_direction_metrics(m_s, cost_model, all_anchors)
            qe_val = evaluate_dataset(m_s, val_card_items)
            ckpt_path = ckpt_dir / f"{obj}_seed{s}.pt"
            m_s.save_checkpoint(
                ckpt_path,
                metadata={
                    "stage": "stage10",
                    "objective": obj,
                    "seed": s,
                    "epochs": args.epochs,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "w_qerr_reg": args.w_qerr_reg,
                    "w_cont_grad": args.w_cont_grad,
                    "directions_source": str(dir_root.relative_to(ROOT)),
                    "train_wall_s": info_s["train_wall_s"],
                    "dev_direction_eval": dm_dev,
                    "readonly_val_qerr": {k: v for k, v in qe_val.items() if k != "worst_5_model"},
                },
            )
            seed_runs.append({
                "seed": s,
                "checkpoint": str(ckpt_path.relative_to(ROOT)),
                "train_wall_s": info_s["train_wall_s"],
                "dev_cos_mean": dm_dev["overall_cosine"].get("mean"),
                "dev_cos_med": dm_dev["overall_cosine"].get("median"),
                "dev_sign": dm_dev["sign_agreement"],
                "dev_top1_regret": dm_dev["candidate_top1_regret"].get("mean"),
                "dev_by_block_sign": dm_dev["by_block_sign"],
                "readonly_val_med_qerr": round(qe_val["model"]["median"], 4),
                "readonly_val_p90_qerr": round(qe_val["model"]["p90"], 4),
                "readonly_val_log_mae": round(qe_val["model"]["log_mae"], 4),
                "readonly_val_by_bench": {
                    b: {"med": round(d["model"]["median"], 3), "p90": round(d["model"]["p90"], 3)}
                    for b, d in qe_val["by_bench"].items()
                },
            })

        # 将配对首种子（seed=42）保存为默认代表权重（其余种子同目录保留，供稳定性核查）
        final_models_summary[obj] = {
            "primary_checkpoint": seed_runs[0]["checkpoint"],
            "mean_train_wall_s": round(float(statistics.mean(r["train_wall_s"] for r in seed_runs)), 3),
            "mean_dev_cos": round(float(statistics.mean(r["dev_cos_mean"] for r in seed_runs)), 4),
            "mean_dev_sign": round(float(statistics.mean(r["dev_sign"] for r in seed_runs)), 4),
            "mean_readonly_val_med_qerr": round(float(statistics.mean(r["readonly_val_med_qerr"] for r in seed_runs)), 4),
            "mean_readonly_val_p90_qerr": round(float(statistics.mean(r["readonly_val_p90_qerr"] for r in seed_runs)), 4),
            "mean_readonly_val_log_mae": round(float(statistics.mean(r["readonly_val_log_mae"] for r in seed_runs)), 4),
            "per_seed": seed_runs,
        }
        print(
            f"  {obj:20s}: dev_cos={final_models_summary[obj]['mean_dev_cos']:+.4f}, "
            f"dev_sign={final_models_summary[obj]['mean_dev_sign']:.4f}, "
            f"val_med_qerr={final_models_summary[obj]['mean_readonly_val_med_qerr']:.2f}, "
            f"val_p90={final_models_summary[obj]['mean_readonly_val_p90_qerr']:.2f}, "
            f"val_log_mae={final_models_summary[obj]['mean_readonly_val_log_mae']:.3f}, "
            f"train={final_models_summary[obj]['mean_train_wall_s']:.1f}s",
            flush=True,
        )

    # 5. 步骤 10.6：主动采样标签效率曲线（严格在 dev 3 折留出上对比 random vs active_grad_var）
    active_sampling_summary: dict[str, Any] = {}
    if not args.skip_active_sampling:
        print("\n=== Step 10.6: Active Sampling Label Efficiency (25%/50%/75%/100% Budget on DEV 3-Fold CV) ===", flush=True)
        fractions = (0.25, 0.50, 0.75, 1.00)
        for frac in fractions:
            frac_key = f"{int(round(frac * 100))}pct"
            active_sampling_summary[frac_key] = {}
            for mode in ("random", "active_grad_var"):
                cos_all, sign_all, reg_all = [], [], []
                for fi, holdout_qids in enumerate(folds):
                    tr_anchors = [a for a in all_anchors if a["query_id"] not in holdout_qids]
                    ho_anchors = [a for a in all_anchors if a["query_id"] in holdout_qids]
                    tr_cards = [c for c in base_dev_cal if c["qid"] not in holdout_qids]
                    n_pool = sum(len(a["perturbations"]) for a in tr_anchors)
                    budget = max(2, int(round(n_pool * frac)))

                    scored = (
                        score_perturbation_uncertainty(base_est, cost_model, tr_anchors, n_mc=8, seed=42 + fi)
                        if mode == "active_grad_var"
                        else None
                    )
                    sub_anchors = select_active_subset(
                        tr_anchors, budget_pairs=budget, mode=mode, scored_items=scored, seed=42 + fi,
                    )
                    # 同时仅纳入所选子集对应查询的 stage10 基数树以保持预算严格对称
                    kept_qids = {a["query_id"] for a in sub_anchors}
                    sub_new = [c for c in stage10_card_items if c["qid"] in kept_qids and c["qid"] not in holdout_qids]
                    m_sub, _ = train_one_objective(
                        "direction_fidelity", base_sd, tr_cards, sub_new, sub_anchors, cost_model,
                        hidden_dim=base_est.hidden_dim,
                        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
                        w_qerr_reg=args.w_qerr_reg, w_cont_grad=args.w_cont_grad,
                        seed=seeds[0] + fi,
                    )
                    dm = evaluate_direction_metrics(m_sub, cost_model, ho_anchors)
                    if dm["overall_cosine"].get("n", 0) > 0:
                        cos_all.append(dm["overall_cosine"]["mean"])
                    if dm["sign_agreement"] is not None:
                        sign_all.append(dm["sign_agreement"])
                    if dm["candidate_top1_regret"].get("n", 0) > 0:
                        reg_all.append(dm["candidate_top1_regret"]["mean"])

                active_sampling_summary[frac_key][mode] = {
                    "budget_frac": frac,
                    "cv_mean_cosine": round(float(statistics.mean(cos_all)), 4) if cos_all else None,
                    "cv_sign_agreement": round(float(statistics.mean(sign_all)), 4) if sign_all else None,
                    "cv_mean_top1_regret": round(float(statistics.mean(reg_all)), 4) if reg_all else None,
                }
            r_m = active_sampling_summary[frac_key]["random"]
            a_m = active_sampling_summary[frac_key]["active_grad_var"]
            print(
                f"  budget={frac_key:5s} | random: cos={r_m['cv_mean_cosine']:+.4f}, sign={r_m['cv_sign_agreement']:.4f}, reg={r_m['cv_mean_top1_regret']:.4f} "
                f"| active: cos={a_m['cv_mean_cosine']:+.4f}, sign={a_m['cv_sign_agreement']:.4f}, reg={a_m['cv_mean_top1_regret']:.4f}",
                flush=True,
            )

    summary = {
        "schema": "ggqo.stage10.train-compare.v1",
        "directions_source": str(dir_root.relative_to(ROOT)),
        "acquisition_cost": dir_summary["acquisition_cost"],
        "hyperparams": {
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "w_qerr_reg": args.w_qerr_reg,
            "w_cont_grad": args.w_cont_grad,
            "seeds": seeds,
            "base_init": str(CARD_PATH.relative_to(ROOT)),
            "n_params": sum(p.numel() for p in base_est.parameters()),
        },
        "stage8_frozen_baseline": {
            "dev_direction": stage8_dir_eval,
            "readonly_val_qerr": {k: v for k, v in stage8_val_qerr.items() if k != "worst_5_model"},
        },
        "real_alpha_sensitivity": real_alpha_sens,
        "dev_3fold_cv": cv_results,
        "final_4_objectives": final_models_summary,
        "active_sampling_cv": active_sampling_summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 10 training comparison summary to {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
