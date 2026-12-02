#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6 方案 B 评估、残差 MLP 训练与梯度求导体检统一入口。

数据集固定采用方案 B（共 167 条，38 条查询，零接触 43 条正式测试集）：
  - stage6-labels.jsonl：94 条实测 + 35 条 30 秒超时（右删失下限 30,000 ms）
  - cpu-reference.jsonl：对应同 38 条查询的纯 CPU 实测（统一 execution_ms 字段）
  - 划分严格遵循 configs/stage5_evaluation.json（dev 27 查询 117 条；val 11 查询 50 条）
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.config import load_env  # noqa: E402
from ggqo.costmodel import (  # noqa: E402
    GreyBoxHeteroCostModel,
    extract_plan_ir,
    load_catalog_stats,
    load_hardware_config,
)
from ggqo.db import explain_json  # noqa: E402
from ggqo.plan import plan_hash  # noqa: E402

EVAL_META_PATH = ROOT / "configs" / "stage5_evaluation.json"
STAGE6_LABELS_PATH = ROOT / "results" / "stage5" / "frozen" / "stage6-labels.jsonl"
CPU_REF_PATH = ROOT / "results" / "stage5" / "frozen" / "cpu-reference.jsonl"
DEFAULT_CONFIG = ROOT / "configs" / "local.yaml"
TIMEOUT_LOWER_BOUND_MS = 30000.0


def fetch_or_load_timeout_plans(env, out_dir: Path, cache_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """为 35 条 TIMEOUT_30S 执行普通 EXPLAIN (FORMAT JSON, VERBOSE) 并逐条校验 plan_sha256。"""
    target_file = cache_path if (cache_path and cache_path.exists()) else (out_dir / "timeout-plans.jsonl")
    if target_file.exists():
        plans = {}
        for line in target_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                plans[obj["run_id"]] = obj
        if len(plans) == 35:
            return plans

    eval_doc = json.loads(EVAL_META_PATH.read_text(encoding="utf-8"))
    labels = [json.loads(l) for l in STAGE6_LABELS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    timeouts = [r for r in labels if r["exec_status"] == "TIMEOUT_30S"]

    plans: dict[str, dict[str, Any]] = {}
    matched = 0
    out_file = out_dir / "timeout-plans.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as fh:
        for r in timeouts:
            qid = f"{r['bench']}:{r['query_id']}"
            sql_path = ROOT / eval_doc["queries"][qid]["sql"]
            sql = sql_path.read_text(encoding="utf-8")
            gucs = r["requested"]["gucs"]
            prelude = [f"SET {k} = {v}" for k, v in gucs.items()]
            doc, _ = explain_json(env, r["db"], sql, prelude, analyze=False)
            plan = doc["Plan"]
            observed_sha = plan_hash(plan)
            ok = observed_sha == r["plan_sha256"]
            if not ok:
                raise RuntimeError(
                    f"超时计划 {qid} [{r['arm']}] plan_sha256 不一致："
                    f"期望 {r['plan_sha256']}，实际 {observed_sha}"
                )
            matched += 1
            entry = {
                "run_id": r["run_id"],
                "source_run_id": r["source_run_id"],
                "qid": qid,
                "arm": r["arm"],
                "expected_plan_sha256": r["plan_sha256"],
                "observed_plan_sha256": observed_sha,
                "plan_sha256_match": ok,
                "plan": plan,
            }
            plans[r["run_id"]] = entry
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[Timeout EXPLAIN] reproduced & verified plan_sha256: {matched}/{len(timeouts)}", flush=True)
    return plans


def build_scheme_b_dataset(timeout_plans: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """构建方案 B 完整 167 条样本，预先解析 plan 与 actual 两套 Plan IR。"""
    eval_doc = json.loads(EVAL_META_PATH.read_text(encoding="utf-8"))
    catalog = load_catalog_stats()
    labels = [json.loads(l) for l in STAGE6_LABELS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    cpus = [json.loads(l) for l in CPU_REF_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    cpu_by_q = {f"{r['query']['bench']}:{r['query']['id']}": r for r in cpus}

    # 读取 94 条实测记录对应的完整 actual.plan
    full_by_rid: dict[str, dict[str, Any]] = {}
    for src in sorted({r["record_source"] for r in labels}):
        with (ROOT / src).open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    obj = json.loads(line)
                    full_by_rid[obj["run_id"]] = obj

    samples: list[dict[str, Any]] = []
    seen_qids: set[str] = set()

    for r in labels:
        qid = f"{r['bench']}:{r['query_id']}"
        seen_qids.add(qid)
        split = eval_doc["queries"][qid]["split"]
        gucs = r.get("requested", {}).get("gucs", {})
        if r["latency_observation"] == "measured":
            plan_json = full_by_rid[r["run_id"]]["actual"]["plan"]
            ir_plan = extract_plan_ir(
                plan_json, bench=r["bench"], card_source="plan", gucs=gucs, catalog_stats=catalog,
            )
            ir_actual = extract_plan_ir(
                plan_json, bench=r["bench"], card_source="actual", gucs=gucs, catalog_stats=catalog,
            )
            samples.append({
                "sample_id": f"{qid}:{r['arm']}:{r['run_id'][:8]}",
                "qid": qid,
                "bench": r["bench"],
                "split": split,
                "arm": r["arm"],
                "is_cpu_ref": False,
                "censored": False,
                "exec_status": r["exec_status"],
                "y_ms": float(r["execution_ms"]),
                "lower_bound_ms": None,
                "ir_plan": ir_plan,
                "ir_actual": ir_actual,
                "pg_total_cost": float(plan_json.get("Total Cost") or 0.0),
            })
        else:
            plan_json = timeout_plans[r["run_id"]]["plan"]
            ir_plan = extract_plan_ir(
                plan_json, bench=r["bench"], card_source="plan", gucs=gucs, catalog_stats=catalog,
            )
            samples.append({
                "sample_id": f"{qid}:{r['arm']}:{r['run_id'][:8]}",
                "qid": qid,
                "bench": r["bench"],
                "split": split,
                "arm": r["arm"],
                "is_cpu_ref": False,
                "censored": True,
                "exec_status": "TIMEOUT_30S",
                "y_ms": None,
                "lower_bound_ms": TIMEOUT_LOWER_BOUND_MS,
                "ir_plan": ir_plan,
                "ir_actual": None,
                "pg_total_cost": float(plan_json.get("Total Cost") or 0.0),
            })

    # 并入方案 B：同 38 条查询的纯 CPU 实测参照
    for qid in sorted(seen_qids):
        c = cpu_by_q[qid]
        bench = c["query"]["bench"]
        split = eval_doc["queries"][qid]["split"]
        plan_json = c["actual"]["plan"]
        gucs = c.get("requested", {}).get("gucs", {})
        ir_plan = extract_plan_ir(
            plan_json, bench=bench, card_source="plan", gucs=gucs, catalog_stats=catalog,
        )
        ir_actual = extract_plan_ir(
            plan_json, bench=bench, card_source="actual", gucs=gucs, catalog_stats=catalog,
        )
        samples.append({
            "sample_id": f"{qid}:cpu-ref:{c['run_id'][:8]}",
            "qid": qid,
            "bench": bench,
            "split": split,
            "arm": "cpu-ref",
            "is_cpu_ref": True,
            "censored": False,
            "exec_status": "COMPLETED",
            "y_ms": float(c["timing"]["execution_ms"]),
            "lower_bound_ms": None,
            "ir_plan": ir_plan,
            "ir_actual": ir_actual,
            "pg_total_cost": float(plan_json.get("Total Cost") or 0.0),
        })

    return samples


def compute_metrics(
    samples: list[dict[str, Any]],
    preds_ms: dict[str, float],
    *,
    split_filter: str | None = None,
) -> dict[str, Any]:
    """按方案 B 验收规范计算预测精度、同查询排序、Top-1 遗憾度与跨设备方向准确率。"""
    sub = [s for s in samples if split_filter is None or s["split"] == split_filter]
    meas = [s for s in sub if not s["censored"] and s["sample_id"] in preds_ms]
    cens = [s for s in sub if s["censored"] and s["sample_id"] in preds_ms]

    rel_errs, q_errs, log_abs_errs = [], [], []
    by_bench_qerr: dict[str, list[float]] = defaultdict(list)
    for s in meas:
        y = max(s["y_ms"], 1e-3)
        p = max(preds_ms[s["sample_id"]], 1e-3)
        rel_errs.append(abs(p - y) / y)
        qe = max(p / y, y / p)
        q_errs.append(qe)
        by_bench_qerr[s["bench"]].append(qe)
        log_abs_errs.append(abs(math.log(p) - math.log(y)))

    q_errs_sorted = sorted(q_errs)
    n_m = len(meas)
    p90_q = q_errs_sorted[min(n_m - 1, int(0.9 * n_m))] if n_m else None

    # 超时样本下限满足率（>= 30s 或 >= 15s）与排序位置
    to_ge_30s = sum(1 for s in cens if preds_ms[s["sample_id"]] >= TIMEOUT_LOWER_BOUND_MS)
    to_ge_10s = sum(1 for s in cens if preds_ms[s["sample_id"]] >= 10000.0)

    # 按查询分组计算成对排序准确率、Top-1 遗憾度与 CPU vs GPU 方向准确率
    by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in sub:
        if s["sample_id"] in preds_ms:
            by_q[s["qid"]].append(s)

    pair_meas_ok = pair_meas_tot = 0
    pair_all_ok = pair_all_tot = 0
    cpu_gpu_ok = cpu_gpu_tot = 0
    top1_regrets = []
    top1_exact = 0
    top1_picked_timeout = 0
    to_ranked_slower_ok = to_ranked_slower_tot = 0

    for qid, items in sorted(by_q.items()):
        m_items = [s for s in items if not s["censored"]]
        c_items = [s for s in items if s["censored"]]
        cpu_item = next((s for s in m_items if s["is_cpu_ref"]), None)

        # 仅实测同查询配对（过滤实测差异极小 <1% 的噪声平局？保留全部严格口径不筛除！）
        for a_i in range(len(m_items)):
            for b_i in range(a_i + 1, len(m_items)):
                sa, sb = m_items[a_i], m_items[b_i]
                if sa["y_ms"] == sb["y_ms"]:
                    continue
                pair_meas_tot += 1
                pair_all_tot += 1
                pa, pb = preds_ms[sa["sample_id"]], preds_ms[sb["sample_id"]]
                ok = (pa < pb) == (sa["y_ms"] < sb["y_ms"])
                if ok:
                    pair_meas_ok += 1
                    pair_all_ok += 1

        # 实测 vs 30 秒超时配对（实测 < 30s <= 超时，序关系确定）
        for sm in m_items:
            for sc in c_items:
                if sm["y_ms"] < TIMEOUT_LOWER_BOUND_MS:
                    pair_all_tot += 1
                    to_ranked_slower_tot += 1
                    if preds_ms[sm["sample_id"]] < preds_ms[sc["sample_id"]]:
                        pair_all_ok += 1
                        to_ranked_slower_ok += 1

        # CPU vs GPU 跨设备方向准确率
        if cpu_item is not None:
            p_cpu = preds_ms[cpu_item["sample_id"]]
            y_cpu = cpu_item["y_ms"]
            for s in items:
                if s["is_cpu_ref"]:
                    continue
                p_gpu = preds_ms[s["sample_id"]]
                if s["censored"]:
                    true_cpu_faster = True
                else:
                    true_cpu_faster = y_cpu < s["y_ms"]
                pred_cpu_faster = p_cpu < p_gpu
                cpu_gpu_tot += 1
                if pred_cpu_faster == true_cpu_faster:
                    cpu_gpu_ok += 1

        # Top-1 选优遗憾度（在整个查询的全部可用候选中选预测耗时最小者）
        if m_items:
            best_true = min(m_items, key=lambda s: s["y_ms"])
            best_pred = min(items, key=lambda s: preds_ms[s["sample_id"]])
            if best_pred["censored"]:
                top1_picked_timeout += 1
                top1_regrets.append(TIMEOUT_LOWER_BOUND_MS / max(best_true["y_ms"], 1e-3))
            else:
                reg = best_pred["y_ms"] / max(best_true["y_ms"], 1e-3)
                top1_regrets.append(reg)
                if best_pred["sample_id"] == best_true["sample_id"] or reg <= 1.05:
                    top1_exact += 1

    return {
        "split": split_filter or "all",
        "n_queries": len(by_q),
        "n_measured": n_m,
        "n_censored": len(cens),
        "med_rel_error": round(statistics.median(rel_errs), 4) if rel_errs else None,
        "med_q_error": round(statistics.median(q_errs), 4) if q_errs else None,
        "p90_q_error": round(p90_q, 4) if p90_q is not None else None,
        "mean_log_mae": round(statistics.mean(log_abs_errs), 4) if log_abs_errs else None,
        "q_error_by_bench": {
            b: round(statistics.median(v), 4) for b, v in sorted(by_bench_qerr.items())
        },
        "timeout_ge_30s": {"ok": to_ge_30s, "total": len(cens), "rate": round(to_ge_30s / len(cens), 4) if cens else None},
        "timeout_ge_10s": {"ok": to_ge_10s, "total": len(cens), "rate": round(to_ge_10s / len(cens), 4) if cens else None},
        "timeout_ranked_slower": {
            "ok": to_ranked_slower_ok, "total": to_ranked_slower_tot,
            "rate": round(to_ranked_slower_ok / to_ranked_slower_tot, 4) if to_ranked_slower_tot else None,
        },
        "pairwise_measured": {
            "ok": pair_meas_ok, "total": pair_meas_tot,
            "accuracy": round(pair_meas_ok / pair_meas_tot, 4) if pair_meas_tot else None,
        },
        "pairwise_all": {
            "ok": pair_all_ok, "total": pair_all_tot,
            "accuracy": round(pair_all_ok / pair_all_tot, 4) if pair_all_tot else None,
        },
        "cpu_vs_gpu_direction": {
            "ok": cpu_gpu_ok, "total": cpu_gpu_tot,
            "accuracy": round(cpu_gpu_ok / cpu_gpu_tot, 4) if cpu_gpu_tot else None,
        },
        "top1_regret_median": round(statistics.median(top1_regrets), 4) if top1_regrets else None,
        "top1_regret_mean": round(statistics.mean(top1_regrets), 4) if top1_regrets else None,
        "top1_near_optimal_5pct": {
            "ok": top1_exact, "total": len(by_q),
            "rate": round(top1_exact / len(by_q), 4) if by_q else None,
        },
        "top1_picked_timeout": top1_picked_timeout,
    }


def evaluate_model(
    model: GreyBoxHeteroCostModel,
    samples: list[dict[str, Any]],
    *,
    card_source: str = "plan",
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    preds: dict[str, float] = {}
    details: dict[str, dict[str, Any]] = {}
    model.eval()
    with torch.no_grad():
        for s in samples:
            ir = s["ir_plan"] if card_source == "plan" else s["ir_actual"]
            if ir is None:
                continue
            out = model.evaluate_hard(ir)
            p_ms = float(out["total_ms"].item())
            preds[s["sample_id"]] = p_ms
            details[s["sample_id"]] = {
                "qid": s["qid"],
                "bench": s["bench"],
                "split": s["split"],
                "arm": s["arm"],
                "censored": s["censored"],
                "y_ms": s["y_ms"],
                "pred_ms": round(p_ms, 3),
                "white_ms": round(float(out["white_ms"].item()), 3),
                "op_ms": round(float(out["op_ms"].item()), 3),
                "xfer_ms": round(float(out["xfer_ms"].item()), 3),
                "multipass_ms": round(float(out["multipass_ms"].item()), 3),
                "mem_barrier_ms": round(float(out["mem_barrier_ms"].item()), 3),
                "peak_vram_mib": round(float(out["peak_vram_mib"].item()), 1),
                "residual_delta": round(float(out["residual_delta"].item()), 4),
            }
    return preds, details


def run_whitebox_audit(samples: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    """第 3 步：关闭残差执行纯白盒裸跑验证与误差归因（原生基数正式结果 + 真实基数物理诊断）。"""
    model = GreyBoxHeteroCostModel(use_residual=False)
    preds_plan, det_plan = evaluate_model(model, samples, card_source="plan")
    preds_actual, det_actual = evaluate_model(model, samples, card_source="actual")

    # 同时计算 PostgreSQL 原生 Total Cost * MS_PER_COST 作为同口径参照（仅用于诊断对照）
    ms_per_cost = float(model.hw["pg_unit"]["ms_per_cost"])
    preds_pg = {s["sample_id"]: max(1e-3, s["pg_total_cost"] * ms_per_cost) for s in samples}

    report = {
        "schema": "ggqo.stage6.whitebox-audit.v1",
        "dataset": "scheme_b_167",
        "hardware_config_version": model.hw.get("version"),
        "whitebox_plan_rows": {
            "dev": compute_metrics(samples, preds_plan, split_filter="dev"),
            "val": compute_metrics(samples, preds_plan, split_filter="val"),
            "all": compute_metrics(samples, preds_plan, split_filter=None),
        },
        "whitebox_actual_rows_diagnostic": {
            "dev": compute_metrics(samples, preds_actual, split_filter="dev"),
            "val": compute_metrics(samples, preds_actual, split_filter="val"),
            "all": compute_metrics(samples, preds_actual, split_filter=None),
        },
        "pg_native_cost_reference": {
            "dev": compute_metrics(samples, preds_pg, split_filter="dev"),
            "val": compute_metrics(samples, preds_pg, split_filter="val"),
        },
    }

    # 输出真实基数诊断中偏差最大的前 15 条样本，便于精准定位物理模型改进点
    worst_actual = []
    for sid, d in det_actual.items():
        if d["y_ms"] is None:
            continue
        ratio = d["pred_ms"] / max(d["y_ms"], 1e-3)
        qe = max(ratio, 1.0 / max(ratio, 1e-9))
        worst_actual.append({**d, "ratio_pred_over_true": round(ratio, 3), "q_error": round(qe, 3)})
    worst_actual.sort(key=lambda x: -x["q_error"])
    report["worst_actual_rows_top15"] = worst_actual[:15]

    (out_dir / "whitebox_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    (out_dir / "whitebox_predictions_plan.json").write_text(
        json.dumps(det_plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    (out_dir / "whitebox_predictions_actual.json").write_text(
        json.dumps(det_actual, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return report


def _precompute_whitebox_cache(
    model: GreyBoxHeteroCostModel, samples: list[dict[str, Any]], card_source: str = "plan",
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """白盒硬件常数完全冻结，预计算 (white_ms, plan_features) 以加速残差 MLP 训练与交叉验证。"""
    cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    was_res = model.use_residual
    model.use_residual = False
    model.eval()
    with torch.no_grad():
        for s in samples:
            ir = s["ir_plan"] if card_source == "plan" else s["ir_actual"]
            if ir is None:
                continue
            out = model.evaluate_hard(ir)
            cache[s["sample_id"]] = (out["white_ms"].detach().clone(), out["plan_features"].detach().clone())
    model.use_residual = was_res
    return cache


def _train_residual_on_subset(
    hw_cfg: dict[str, Any],
    train_samples: list[dict[str, Any]],
    wb_cache: dict[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    epochs: int = 300,
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
    lambda_cens: float = 1.0,
    lambda_rank: float = 0.5,
    seed: int = 42,
) -> GreyBoxHeteroCostModel:
    torch.manual_seed(seed)
    model = GreyBoxHeteroCostModel(hw_cfg, use_residual=True)

    # 仅用训练子集统计特征均值与标准差，零验证集泄露
    feats = torch.stack([wb_cache[s["sample_id"]][1] for s in train_samples])
    mean = feats.mean(dim=0)
    std = feats.std(dim=0, unbiased=False).clamp(min=1e-4)
    model.set_feature_norm(mean, std)

    # 仅优化 residual_mlp 的 513 个参数（白盒硬件常数不存在于 parameters()，严格冻结）
    opt = torch.optim.AdamW(model.residual_mlp.parameters(), lr=lr, weight_decay=weight_decay)

    # 预先组装同查询有序配对（实测对 + 实测<超时对）
    by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in train_samples:
        by_q[s["qid"]].append(s)
    ordered_pairs: list[tuple[str, str]] = []  # (faster_sid, slower_sid)
    for items in by_q.values():
        ms = [s for s in items if not s["censored"]]
        cs = [s for s in items if s["censored"]]
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                if ms[i]["y_ms"] < ms[j]["y_ms"] * 0.98:
                    ordered_pairs.append((ms[i]["sample_id"], ms[j]["sample_id"]))
                elif ms[j]["y_ms"] < ms[i]["y_ms"] * 0.98:
                    ordered_pairs.append((ms[j]["sample_id"], ms[i]["sample_id"]))
        for sm in ms:
            for sc in cs:
                if sm["y_ms"] < TIMEOUT_LOWER_BOUND_MS:
                    ordered_pairs.append((sm["sample_id"], sc["sample_id"]))

    meas_sids = [s["sample_id"] for s in train_samples if not s["censored"]]
    meas_y_log = torch.tensor(
        [math.log(max(s["y_ms"], 1e-3)) for s in train_samples if not s["censored"]],
        dtype=torch.float32,
    )
    cens_sids = [s["sample_id"] for s in train_samples if s["censored"]]
    log_lb = math.log(TIMEOUT_LOWER_BOUND_MS)

    all_sids = [s["sample_id"] for s in train_samples]
    sid_to_idx = {sid: idx for idx, sid in enumerate(all_sids)}
    w_all = torch.stack([wb_cache[sid][0] for sid in all_sids])
    f_all = torch.stack([wb_cache[sid][1] for sid in all_sids])
    meas_idx = torch.tensor([sid_to_idx[sid] for sid in meas_sids], dtype=torch.long)
    cens_idx = torch.tensor([sid_to_idx[sid] for sid in cens_sids], dtype=torch.long)
    fast_idx = torch.tensor([sid_to_idx[a] for a, _ in ordered_pairs], dtype=torch.long)
    slow_idx = torch.tensor([sid_to_idx[b] for _, b in ordered_pairs], dtype=torch.long)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred_all = model(w_all, f_all)
        log_pred = torch.log(pred_all.clamp(min=1e-4))

        loss_meas = F.huber_loss(log_pred[meas_idx], meas_y_log, delta=0.5)
        if len(cens_idx) > 0:
            loss_cens = (F.relu(log_lb - log_pred[cens_idx]) ** 2).mean()
        else:
            loss_cens = torch.zeros(())
        if len(fast_idx) > 0:
            # 软边际成对排序损失（目标：log_pred[slow] - log_pred[fast] >= margin）
            margin = 0.08
            loss_rank = F.softplus(margin - (log_pred[slow_idx] - log_pred[fast_idx])).mean()
        else:
            loss_rank = torch.zeros(())

        loss = loss_meas + lambda_cens * loss_cens + lambda_rank * loss_rank
        loss.backward()
        opt.step()

    model.eval()
    return model


def run_residual_training(
    samples: list[dict[str, Any]], out_dir: Path, write_checkpoint: Path | None = None,
) -> dict[str, Any]:
    """第 4 步：冻结白盒，在开发集内做按查询分组的 5 折交叉验证选超参，再在完整 dev 训练并在 val 验收。"""
    hw_cfg = load_hardware_config()
    wb_model = GreyBoxHeteroCostModel(hw_cfg, use_residual=False)
    wb_cache = _precompute_whitebox_cache(wb_model, samples, card_source="plan")

    dev_samples = [s for s in samples if s["split"] == "dev"]
    val_samples = [s for s in samples if s["split"] == "val"]
    dev_qids = sorted({s["qid"] for s in dev_samples})

    # 仅在 dev 内部做 5 折查询分组交叉验证选择正则与轮次（绝不看 val）
    folds = [set(dev_qids[k::5]) for k in range(5)]
    grid = [
        {"epochs": 150, "weight_decay": 5e-2, "lambda_rank": 0.3},
        {"epochs": 250, "weight_decay": 2e-2, "lambda_rank": 0.5},
        {"epochs": 300, "weight_decay": 1e-2, "lambda_rank": 0.5},
        {"epochs": 200, "weight_decay": 5e-2, "lambda_rank": 0.8},
    ]
    cv_results = []
    for cfg in grid:
        oof_preds: dict[str, float] = {}
        for fold_qids in folds:
            tr = [s for s in dev_samples if s["qid"] not in fold_qids]
            va = [s for s in dev_samples if s["qid"] in fold_qids]
            m = _train_residual_on_subset(
                hw_cfg, tr, wb_cache,
                epochs=cfg["epochs"], weight_decay=cfg["weight_decay"], lambda_rank=cfg["lambda_rank"],
            )
            with torch.no_grad():
                for s in va:
                    w, f = wb_cache[s["sample_id"]]
                    oof_preds[s["sample_id"]] = float(m(w, f).item())
        metrics_cv = compute_metrics(dev_samples, oof_preds, split_filter="dev")
        # 综合排序准确率与对数误差选择最优超参
        score = (metrics_cv["pairwise_all"]["accuracy"] or 0.0) - 0.15 * (metrics_cv["mean_log_mae"] or 1.0)
        cv_results.append({"hyperparams": cfg, "dev_5fold_oof": metrics_cv, "cv_score": round(score, 4)})
        print(
            f"  [5-fold dev CV] cfg={cfg} -> med_q={metrics_cv['med_q_error']} "
            f"log_mae={metrics_cv['mean_log_mae']} pair_all={metrics_cv['pairwise_all']['accuracy']} "
            f"cpu_gpu={metrics_cv['cpu_vs_gpu_direction']['accuracy']}",
            flush=True,
        )

    best_cv = max(cv_results, key=lambda x: x["cv_score"])
    best_hp = best_cv["hyperparams"]

    # 用最优超参在完整 dev 上训练最终残差 MLP，并在独立留出 val 验收
    final_model = _train_residual_on_subset(
        hw_cfg, dev_samples, wb_cache,
        epochs=best_hp["epochs"], weight_decay=best_hp["weight_decay"], lambda_rank=best_hp["lambda_rank"],
    )

    preds_wb, _ = evaluate_model(wb_model, samples, card_source="plan")
    preds_gb, det_gb = evaluate_model(final_model, samples, card_source="plan")

    ckpt_payload = {
        "schema": "ggqo.stage6.residual-checkpoint.v1",
        "hardware_config_version": hw_cfg.get("version"),
        "plan_feat_dim": final_model.plan_feat_dim,
        "residual_bound": final_model.residual_bound,
        "hyperparams": best_hp,
        "state_dict": final_model.state_dict(),
    }
    torch.save(ckpt_payload, out_dir / "residual_checkpoint.pt")
    if write_checkpoint is not None:
        write_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt_payload, write_checkpoint)

    deltas = [abs(d["residual_delta"]) for d in det_gb.values()]
    report = {
        "schema": "ggqo.stage6.residual-eval.v1",
        "dataset": "scheme_b_167",
        "trainable_params": sum(p.numel() for p in final_model.residual_mlp.parameters()),
        "selected_hyperparams": best_hp,
        "dev_5fold_cv": cv_results,
        "residual_delta_abs_max": round(max(deltas), 4),
        "residual_delta_abs_median": round(statistics.median(deltas), 4),
        "whitebox_vs_greybox": {
            "dev_whitebox": compute_metrics(samples, preds_wb, split_filter="dev"),
            "dev_greybox": compute_metrics(samples, preds_gb, split_filter="dev"),
            "val_whitebox": compute_metrics(samples, preds_wb, split_filter="val"),
            "val_greybox": compute_metrics(samples, preds_gb, split_filter="val"),
        },
    }
    (out_dir / "residual_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    (out_dir / "greybox_predictions_plan.json").write_text(
        json.dumps(det_gb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return report


def run_gradient_checkup(
    samples: list[dict[str, Any]], checkpoint_path: Path, out_dir: Path,
) -> dict[str, Any]:
    """第 5 步：冻结全部模型参数，对连续变量 (q, f) 执行多起点梯度下降体检与全轨迹离散重评。"""
    hw_cfg = load_hardware_config()
    model = GreyBoxHeteroCostModel(hw_cfg, use_residual=True)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    checks: dict[str, Any] = {}

    # 1. 大表重算自动滑向 GPU（q -> 1）
    logit_big = torch.tensor(0.0, requires_grad=True)  # 初值 q = 0.5
    opt = torch.optim.Adam([logit_big], lr=0.25)
    traj_big = []
    for _ in range(50):
        opt.zero_grad()
        q = torch.sigmoid(logit_big)
        t = model.op_scan_ms(6_000_000.0, 128.0, q, workers=0.0, to_cpu=0.0)
        t.backward()
        assert torch.isfinite(logit_big.grad), "大表扫描梯度出现 NaN/Inf"
        traj_big.append((round(float(q.item()), 4), round(float(t.item()), 2)))
        opt.step()
    checks["large_table_moves_to_gpu"] = {
        "q_start": traj_big[0][0], "q_end": round(float(torch.sigmoid(logit_big).item()), 4),
        "ms_start": traj_big[0][1], "ms_end": traj_big[-1][1],
        "passed": float(torch.sigmoid(logit_big).item()) > 0.95,
    }

    # 2. 极小表或高回传窄任务自动滑向 CPU（q -> 0）
    logit_small = torch.tensor(0.0, requires_grad=True)
    opt = torch.optim.Adam([logit_small], lr=0.25)
    for _ in range(50):
        opt.zero_grad()
        q = torch.sigmoid(logit_small)
        t = model.op_scan_ms(5_000.0, 16.0, q, workers=0.0, to_cpu=1.0)
        t.backward()
        assert torch.isfinite(logit_small.grad), "极小表扫描梯度出现 NaN/Inf"
        opt.step()
    checks["small_table_moves_to_cpu"] = {
        "q_end": round(float(torch.sigmoid(logit_small).item()), 4),
        "passed": float(torch.sigmoid(logit_small).item()) < 0.05,
    }

    # 3. 高输出跨边界扫描（返回 500 万行到 CPU 父节点）自动滑向 CPU（q -> 0）
    logit_d2h = torch.tensor(0.0, requires_grad=True)
    opt = torch.optim.Adam([logit_d2h], lr=0.25)
    for _ in range(50):
        opt.zero_grad()
        q = torch.sigmoid(logit_d2h)
        t_scan = model.op_scan_ms(5_000_000.0, 48.0, q, workers=2.0, to_cpu=0.0)
        t_xfer = model.edge_transfer_ms(5_000_000.0 * 72.0, 5_000_000.0, q, 0.0, 0.0, workers=2.0)
        (t_scan + t_xfer).backward()
        assert torch.isfinite(logit_d2h.grad)
        opt.step()
    checks["heavy_d2h_moves_to_cpu"] = {
        "q_end": round(float(torch.sigmoid(logit_d2h).item()), 4),
        "passed": float(torch.sigmoid(logit_d2h).item()) < 0.05,
    }

    # 4. 嵌套循环参数化索引内表自动保留在 CPU（q_inner -> 0）
    logit_nl = torch.tensor(0.0, requires_grad=True)
    opt = torch.optim.Adam([logit_nl], lr=0.25)
    for _ in range(50):
        opt.zero_grad()
        q = torch.sigmoid(logit_nl)
        t = model.op_nested_loop_ms(
            5000.0, 100_000.0, 3_000_000.0, q_inner=q, is_indexed_cpu=True, indexed_match_rows=2.0,
        )
        t.backward()
        assert torch.isfinite(logit_nl.grad)
        opt.step()
    checks["nl_indexed_inner_stays_cpu"] = {
        "q_end": round(float(torch.sigmoid(logit_nl).item()), 4),
        "passed": float(torch.sigmoid(logit_nl).item()) < 0.05,
    }

    # 5. 真实验证集计划树多起点（3 起点 × 50 步）梯度下降 + 全轨迹离散硬复核（借鉴 Felix 全轨迹收割）
    val_cpu_plans = [s for s in samples if s["split"] == "val" and s["is_cpu_ref"]][:5]
    tree_checks = []
    all_grads_finite = True
    all_hard_safe = True
    for s in val_cpu_plans:
        ir = s["ir_plan"]
        n_ops = len(ir["ops"])
        n_edges = len(ir["edges"])
        visited_discrete: dict[tuple[int, ...], tuple[float, bool]] = {}
        init_hard = float(model.evaluate_hard(ir)["total_ms"].item())
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            q_logits = torch.randn(n_ops) * 0.5
            q_logits.requires_grad_(True)
            f_logits = torch.zeros(max(1, n_edges), requires_grad=True)
            opt = torch.optim.Adam([q_logits, f_logits], lr=0.15)
            for _ in range(50):
                opt.zero_grad()
                q_prob = torch.sigmoid(q_logits)
                f_prob = torch.sigmoid(f_logits[:n_edges]) if n_edges > 0 else torch.empty(0)
                out = model.evaluate_soft(ir, q_override=q_prob, f_override=f_prob)
                out["total_ms"].backward()
                if not (torch.all(torch.isfinite(q_logits.grad)) and torch.all(torch.isfinite(f_logits.grad))):
                    all_grads_finite = False
                # 全轨迹收割：记录离散化后的唯一硬计划并用 evaluate_hard 精确重评与显存校验
                q_bin = tuple(int(v >= 0.5) for v in q_prob.detach().tolist())
                if q_bin not in visited_discrete:
                    with torch.no_grad():
                        h_out = model.evaluate_hard(ir, q_override=q_prob.detach(), f_override=f_prob.detach())
                    visited_discrete[q_bin] = (
                        float(h_out["total_ms"].item()), bool(h_out["discrete_check"]["safe"]),
                    )
                opt.step()
        safe_candidates = [ms for ms, safe in visited_discrete.values() if safe]
        if not safe_candidates:
            all_hard_safe = False
        best_safe_ms = min(safe_candidates) if safe_candidates else None
        tree_checks.append({
            "qid": s["qid"],
            "n_ops": n_ops,
            "unique_harvested_plans": len(visited_discrete),
            "safe_plans": len(safe_candidates),
            "init_hard_ms": round(init_hard, 2),
            "best_harvested_safe_ms": round(best_safe_ms, 2) if best_safe_ms is not None else None,
        })

    checks["multi_start_tree_harvest"] = {
        "all_grads_finite": all_grads_finite,
        "all_queries_have_safe_hard_plan": all_hard_safe,
        "queries": tree_checks,
        "passed": all_grads_finite and all_hard_safe,
    }
    checks["overall_passed"] = all(c["passed"] for c in checks.values() if isinstance(c, dict) and "passed" in c)
    (out_dir / "gradient_checkup.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout-cache", type=Path, default=None)
    parser.add_argument("--phase", choices=("whitebox", "train", "gradcheck", "all"), default="all")
    parser.add_argument("--write-checkpoint", type=Path, default=None)
    args = parser.parse_args(argv)

    env = load_env(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    timeout_plans = fetch_or_load_timeout_plans(env, args.out, cache_path=args.timeout_cache)
    samples = build_scheme_b_dataset(timeout_plans)
    n_dev = sum(1 for s in samples if s["split"] == "dev")
    n_val = sum(1 for s in samples if s["split"] == "val")
    print(f"[Scheme B] loaded {len(samples)} samples (dev={n_dev}, val={n_val})", flush=True)

    if args.phase in ("whitebox", "all"):
        wb = run_whitebox_audit(samples, args.out)
        print("=== Step 3 Pure White-Box Audit (Scheme B) ===")
        for label, key in (
            ("WhiteBox (Plan Rows)  dev", ("whitebox_plan_rows", "dev")),
            ("WhiteBox (Plan Rows)  val", ("whitebox_plan_rows", "val")),
            ("WhiteBox (Actual Diag) dev", ("whitebox_actual_rows_diagnostic", "dev")),
            ("WhiteBox (Actual Diag) val", ("whitebox_actual_rows_diagnostic", "val")),
            ("PG Native Cost Ref    val", ("pg_native_cost_reference", "val")),
        ):
            m = wb[key[0]][key[1]]
            print(
                f"  {label:28s}: med_q={m['med_q_error']}  p90_q={m['p90_q_error']}  "
                f"med_re={m['med_rel_error']}  pair_m={m['pairwise_measured']['accuracy']}  "
                f"pair_all={m['pairwise_all']['accuracy']}  cpu_gpu={m['cpu_vs_gpu_direction']['accuracy']}  "
                f"top1_reg={m['top1_regret_median']}  to>=30s={m['timeout_ge_30s']['ok']}/{m['timeout_ge_30s']['total']}",
                flush=True,
            )

    if args.phase in ("train", "all"):
        tr = run_residual_training(samples, args.out, write_checkpoint=args.write_checkpoint)
        print("=== Step 4 Residual MLP Evaluation (Scheme B) ===")
        for k in ("dev_whitebox", "dev_greybox", "val_whitebox", "val_greybox"):
            m = tr["whitebox_vs_greybox"][k]
            print(
                f"  {k:16s}: med_q={m['med_q_error']}  p90_q={m['p90_q_error']}  "
                f"med_re={m['med_rel_error']}  log_mae={m['mean_log_mae']}  "
                f"pair_m={m['pairwise_measured']['accuracy']}  pair_all={m['pairwise_all']['accuracy']}  "
                f"cpu_gpu={m['cpu_vs_gpu_direction']['accuracy']}  top1_reg={m['top1_regret_median']}",
                flush=True,
            )

    if args.phase in ("gradcheck", "all"):
        ckpt_path = args.out / "residual_checkpoint.pt"
        if not ckpt_path.exists() and args.write_checkpoint and args.write_checkpoint.exists():
            ckpt_path = args.write_checkpoint
        gc = run_gradient_checkup(samples, ckpt_path, args.out)
        print("=== Step 5 Gradient Checkup ===")
        print(json.dumps(gc, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
