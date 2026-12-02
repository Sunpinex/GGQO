# -*- coding: utf-8 -*-
"""阶段 8：基础可微基数估计器（PyTorch 递归树与连续结构特征版）。

设计定位（对应《实验设计》§5.6、§6 与 §11.3 阶段 8 第 4 项）：
1. 以物理独立性/外键连接锚点（log1p(c_L) + log1p(c_R) - log1p(max(N_L, N_R))）为骨架，
   叠加轻量级 PyTorch 残差 MLP 学习多表相关性修正；
2. 完整支持两类调用：
   - 离散二叉连接树（DiscretePlan / 子集 DP）：仅从基表筛选估计出发自底向上递归预测；
   - 连续结构松弛（ContinuousPlanState）：接收随软邻接/Matrix-Tree 边概率变化的连续特征 X(φ)，
     使梯度 ∂T/∂c · ∂c/∂φ 处处有限且非零；
3. 保留旧版线性闭式接口（featurize / fit / predict_log / predict_rows / loss_grad / save）
   以保持对既有脚本与测试的向后兼容。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .representation import (
    ContinuousPlanState,
    DecodeLimits,
    DiscretePlan,
    JoinTreeNode,
    QueryGraph,
)

# =============================================================================
# 向后兼容旧版线性接口（供阶段 9 旧脚手架过渡期使用）
# =============================================================================

FEATURES = ["bias", "log_left", "log_right", "equality",
            "hash", "merge", "nestloop", "log_left_width", "log_right_width"]


def featurize(rec: dict) -> np.ndarray:
    return np.array([
        1.0,
        math.log1p(max(0.0, rec["left_card"])),
        math.log1p(max(0.0, rec["right_card"])),
        float(rec.get("equality", 0)),
        1.0 if "Hash" in rec.get("join_type", "") else 0.0,
        1.0 if "Merge" in rec.get("join_type", "") else 0.0,
        1.0 if rec.get("join_type") == "Nested Loop" else 0.0,
        math.log1p(max(0, rec.get("left_width", 0))),
        math.log1p(max(0, rec.get("right_width", 0))),
    ], dtype=float)


def fit(records: list[dict]) -> dict:
    X = np.stack([featurize(r) for r in records])
    y = np.log1p(np.array([max(0.0, r["out_card"]) for r in records]))
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    return {"features": FEATURES, "weights": [float(v) for v in w]}


def predict_log(params: dict, rec: dict) -> float:
    w = np.array(params["weights"])
    return float(w @ featurize(rec))


def predict_rows(params: dict, rec: dict) -> float:
    return math.expm1(predict_log(params, rec))


def loss_grad(params: dict, records: list[dict]) -> tuple[float, np.ndarray]:
    X = np.stack([featurize(r) for r in records])
    y = np.log1p(np.array([max(0.0, r["out_card"]) for r in records]))
    w = np.array(params["weights"])
    resid = X @ w - y
    loss = float(0.5 * np.mean(resid ** 2))
    grad = X.T @ resid / len(records)
    return loss, grad


def save(path: str, params: dict, extra: dict | None = None) -> None:
    payload = dict(params)
    if extra:
        payload.update(extra)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)


# =============================================================================
# 阶段 8 正式 PyTorch 可微基础基数估计器（§6）
# =============================================================================

CARD_FEATURE_NAMES: tuple[str, ...] = (
    "log_card_product",
    "log_card_ratio",
    "log_min_card",
    "log_max_card",
    "log_left_base",
    "log_right_base",
    "log_left_sel",
    "log_right_sel",
    "log_indep_anchor",
    "log_corr_gap",
    "log_key_dom",
    "key_vs_base_ratio",
    "pk_fk_frac",
    "log_distinct_ecs",
    "log_left_rels",
    "log_right_rels",
    "log_total_rels",
    "edge_weight_between",
    "cycle_density",
    "log_local_preds_sum",
    "log_left_width",
    "log_right_width",
    "is_tpch",
    "is_tpcds",
    "is_job",
)

NUM_CARD_FEATURES = len(CARD_FEATURE_NAMES)


def _smax(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return 0.5 * (a + b + torch.sqrt((a - b) ** 2 + eps * eps))


def _smin(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return 0.5 * (a + b - torch.sqrt((a - b) ** 2 + eps * eps))


def _sminmax(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-3) -> tuple[torch.Tensor, torch.Tensor]:
    """一次平方根同步返回 (smin, smax)，将平滑最值的 autograd 节点减半。"""
    diff = a - b
    rad = torch.sqrt(diff * diff + (eps * eps))
    s = a + b
    return 0.5 * (s - rad), 0.5 * (s + rad)


def _bench_onehot(bench: str, *, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b = (bench or "").lower()
    return (
        torch.tensor(1.0 if b == "tpch" else 0.0, dtype=dtype, device=device),
        torch.tensor(1.0 if b == "tpcds" else 0.0, dtype=dtype, device=device),
        torch.tensor(1.0 if b == "job" else 0.0, dtype=dtype, device=device),
    )


def build_join_step_features(
    *,
    log_left_card: torch.Tensor,
    log_right_card: torch.Tensor,
    log_left_base: torch.Tensor,
    log_right_base: torch.Tensor,
    n_left_rels: torch.Tensor,
    n_right_rels: torch.Tensor,
    edge_weight_between: torch.Tensor,
    n_local_preds: torch.Tensor,
    left_width: torch.Tensor,
    right_width: torch.Tensor,
    bench: str,
    log_key_dom: torch.Tensor | None = None,
    log_non_null: torch.Tensor | None = None,
    pk_fk_frac: torch.Tensor | None = None,
    n_distinct_ecs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """构造单步连接的 25 维可微特征向量与基于 pg_stats 真实连接键 NDV 的物理独立性锚点。

    所有输入均为 PyTorch 张量，保证对左右子基数与连续结构权重（edge_weight_between、
    log_key_dom 等）处处可导。
    """
    zero = torch.zeros_like(log_left_card)
    one = torch.ones_like(log_left_card)

    log_min_c, log_max_c = _sminmax(log_left_card, log_right_card)
    log_min_b, log_max_b = _sminmax(log_left_base, log_right_base)

    log_sel_l = (log_left_card - log_left_base).clamp(-20.0, 5.0)
    log_sel_r = (log_right_card - log_right_base).clamp(-20.0, 5.0)
    log_sel_min, log_sel_max = _sminmax(log_sel_l, log_sel_r)

    # 真实连接键 NDV 分母（来自 pg_stats，等价类去重），缺失时回退 log_max_b
    key_dom = log_max_b if log_key_dom is None else log_key_dom
    nn_log = zero if log_non_null is None else log_non_null
    pk_f = zero if pk_fk_frac is None else pk_fk_frac
    n_ecs = one if n_distinct_ecs is None else n_distinct_ecs

    # 经典关系代数独立性连接公式：c_L * c_R * non_null / prod_{ec} ndv_ec
    raw_indep = log_left_card + log_right_card + nn_log - key_dom
    log_indep_anchor = F.softplus(raw_indep, beta=2.0).clamp(max=22.0)

    # 区分 PK-FK（key_vs_base ≈ 0）与多对多膨胀（key_vs_base << 0，如 tpch:5 nationkey ndv=25）
    key_vs_base = (key_dom - log_max_b).clamp(-15.0, 15.0)
    log_corr_gap = (log_min_c - log_indep_anchor).clamp(-15.0, 15.0)

    tot_rels = (n_left_rels + n_right_rels).clamp(min=2.0)
    cycle_density = edge_weight_between / tot_rels

    min_rels, max_rels = _sminmax(n_left_rels, n_right_rels)
    min_w, max_w = _sminmax(left_width, right_width)

    b_low = (bench or "").lower()
    t_tpch = one if b_low == "tpch" else zero
    t_tpcds = one if b_low == "tpcds" else zero
    t_job = one if b_low == "job" else zero

    feats = torch.stack([
        log_left_card + log_right_card,
        (log_max_c - log_min_c).clamp(min=0.0),
        log_min_c,
        log_max_c,
        log_min_b,
        log_max_b,
        log_sel_min,
        log_sel_max,
        log_indep_anchor,
        log_corr_gap,
        key_dom,
        key_vs_base,
        pk_f,
        torch.log1p(n_ecs.clamp(min=0.0)),
        torch.log1p(min_rels.clamp(min=0.0)),
        torch.log1p(max_rels.clamp(min=0.0)),
        torch.log1p(tot_rels),
        torch.log1p(edge_weight_between.clamp(min=0.0)),
        cycle_density,
        torch.log1p(n_local_preds.clamp(min=0.0)),
        torch.log1p(min_w.clamp(min=0.0)),
        torch.log1p(max_w.clamp(min=0.0)),
        t_tpch,
        t_tpcds,
        t_job,
    ], dim=-1)
    return feats, log_indep_anchor


class DiffCardinalityEstimator(nn.Module):
    """阶段 8 基础可微基数估计器（物理外键独立性锚点 + 限幅对数空间 MLP 修正）。

    输出公式：
        log1p(c_hat) = softplus(log_indep_anchor + max_log_shift * tanh(MLP(z)))
    其中 z 为基于开发集统计标准化的 21 维可微特征向量。
    """

    def __init__(
        self,
        in_features: int = NUM_CARD_FEATURES,
        hidden_dim: int = 48,
        max_log_shift: float = 10.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.max_log_shift = float(max_log_shift)

        self.register_buffer("feat_mean", torch.zeros(in_features))
        self.register_buffer("feat_std", torch.ones(in_features))

        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # 末层近零初始化，确保训练起点贴近物理独立性锚点
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def set_feature_norm(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        with torch.no_grad():
            self.feat_mean.copy_(mean.to(self.feat_mean))
            self.feat_std.copy_(std.to(self.feat_std).clamp(min=1e-3))

    def forward_step(
        self,
        feats: torch.Tensor,
        log_indep_anchor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """根据单步（或批量）特征向量与独立性锚点，输出 (log1p(c_hat), c_hat)。"""
        z = ((feats - self.feat_mean) / self.feat_std).clamp(-10.0, 10.0)
        if not self.training:
            # 评估态直接调用底层函数原语，消除 nn.Sequential 逐层 Python 钩子开销（与 self.net(z) 数值完全一致）
            l0, ln0, _, _, l1, ln1, _, l2 = self.net
            h = F.linear(z, l0.weight, l0.bias)
            h = F.layer_norm(h, ln0.normalized_shape, ln0.weight, ln0.bias, ln0.eps)
            h = F.silu(h)
            h = F.linear(h, l1.weight, l1.bias)
            h = F.layer_norm(h, ln1.normalized_shape, ln1.weight, ln1.bias, ln1.eps)
            h = F.silu(h)
            out = F.linear(h, l2.weight, l2.bias).squeeze(-1)
        else:
            out = self.net(z).squeeze(-1)
        delta = self.max_log_shift * torch.tanh(out)
        # 对数输出上限 22（约 3.6e9 行），防止递归展开数值爆炸
        log_pred = F.softplus(log_indep_anchor + delta, beta=2.0).clamp(max=22.0)
        rows_pred = torch.expm1(log_pred).clamp(min=0.0)
        return log_pred, rows_pred

    def predict_join_node(
        self,
        graph: QueryGraph,
        node: JoinTreeNode,
        *,
        edge_weights: dict[tuple[int, int], torch.Tensor] | None = None,
        scan_rows_override: dict[str, float | torch.Tensor] | None = None,
    ) -> dict[tuple[str, ...], dict[str, torch.Tensor]]:
        """自底向上按树高度分层批量计算连接树每个子节点的对数基数、行数与底层基表尺度。

        当传入 edge_weights（如 ContinuousPlanState 的 Matrix-Tree 边概率或 ST 边掩码）时，
        所有节点预测均对 edge_weights 保持完整 PyTorch 计算图，支持 ∂c/∂s_e 反传。
        """
        dtype = self.feat_mean.dtype
        device = self.feat_mean.device
        memo: dict[tuple[str, ...], dict[str, torch.Tensor]] = {}
        alias_to_idx = graph._alias_to_idx

        def _t(v: float | torch.Tensor) -> torch.Tensor:
            if isinstance(v, torch.Tensor):
                return v.to(dtype=dtype, device=device)
            return torch.tensor(float(v), dtype=dtype, device=device)

        levels: list[list[JoinTreeNode]] = []
        leaves_list: list[JoinTreeNode] = []

        def _collect(cur: JoinTreeNode) -> int:
            if cur.is_leaf:
                leaves_list.append(cur)
                return 0
            assert cur.outer is not None and cur.inner is not None
            h = 1 + max(_collect(cur.outer), _collect(cur.inner))
            while len(levels) < h:
                levels.append([])
            levels[h - 1].append(cur)
            return h

        _collect(node)

        # 高度 0：所有叶节点（无 scan_rows_override 时复用静态叶状态缓存，避免每步重建 45 个标量张量）
        if scan_rows_override is None:
            lcache = getattr(graph, "_leaf_card_state_cache", None)
            if lcache is None:
                lcache = {}
                graph._leaf_card_state_cache = lcache
            lkey = (str(dtype), str(device))
            cached_leaves = lcache.get(lkey)
            if cached_leaves is None:
                one_s = torch.ones((), dtype=dtype, device=device)
                cached_leaves = {}
                for alias in graph.relations:
                    rows = torch.tensor(
                        max(0.0, float(graph.rows.get(alias, graph.base_rows.get(alias, 1000.0)))),
                        dtype=dtype, device=device,
                    )
                    base = torch.tensor(
                        max(1.0, float(graph.base_rows.get(alias, max(1.0, float(rows.item()))))),
                        dtype=dtype, device=device,
                    )
                    width = torch.tensor(
                        max(4.0, float(graph.widths.get(alias, 64.0))),
                        dtype=dtype, device=device,
                    )
                    n_lpred = torch.tensor(
                        float(len(graph.local_predicates.get(alias, []))),
                        dtype=dtype, device=device,
                    )
                    cached_leaves[alias] = {
                        "log_rows": torch.log1p(rows),
                        "rows": rows,
                        "log_base": torch.log1p(base),
                        "n_rels": one_s,
                        "n_local_preds": n_lpred,
                        "width": width,
                    }
                lcache[lkey] = cached_leaves
            for cur in leaves_list:
                key = cur.aliases if len(cur.aliases) == 1 else tuple(sorted(cur.aliases))
                memo[key] = cached_leaves[cur.aliases[0]]
        else:
            one_s = torch.ones((), dtype=dtype, device=device)
            for cur in leaves_list:
                key = cur.aliases if len(cur.aliases) == 1 else tuple(sorted(cur.aliases))
                alias = cur.aliases[0]
                if alias in scan_rows_override:
                    rows = _t(scan_rows_override[alias]).clamp(min=0.0)
                else:
                    rows = _t(graph.rows.get(alias, graph.base_rows.get(alias, 1000.0))).clamp(min=0.0)
                base_val = graph.base_rows.get(alias, max(1.0, float(rows.detach().item())))
                base = _t(base_val).clamp(min=1.0)
                width = _t(graph.widths.get(alias, 64.0)).clamp(min=4.0)
                n_lpred = _t(len(graph.local_predicates.get(alias, [])))
                memo[key] = {
                    "log_rows": torch.log1p(rows),
                    "rows": rows,
                    "log_base": torch.log1p(base),
                    "n_rels": one_s,
                    "n_local_preds": n_lpred,
                    "width": width,
                }

        # 高度 1..H：同高度内部连接节点按层批量执行一次 MLP 前向
        # 当 scan_rows_override is None 时，每个 (l_mask, r_mask) 割的 13 维静态特征与合并元数据恒定，缓存复用
        if scan_rows_override is None:
            fcache = getattr(graph, "_cut_static_feat_cache", None)
            if fcache is None:
                fcache = {}
                graph._cut_static_feat_cache = fcache
            b_low = (graph.bench or "").lower()
            b_tpch = 1.0 if b_low == "tpch" else 0.0
            b_tpcds = 1.0 if b_low == "tpcds" else 0.0
            b_job = 1.0 if b_low == "job" else 0.0
            one_s_l = torch.ones((), dtype=dtype, device=device)

            def _get_cut_meta(cur: JoinTreeNode, ls: dict[str, torch.Tensor], rs: dict[str, torch.Tensor]) -> dict[str, Any]:
                assert cur.outer is not None and cur.inner is not None
                l_mask = 0
                for a in cur.outer.aliases:
                    l_mask |= (1 << alias_to_idx[a])
                r_mask = 0
                for a in cur.inner.aliases:
                    r_mask |= (1 << alias_to_idx[a])
                ck = (l_mask, r_mask, str(dtype), str(device))
                cm_item = fcache.get(ck)
                if cm_item is not None:
                    return cm_item
                st = graph.cut_static_info(l_mask, r_mask)
                l_lb = float(ls["log_base"].item())
                r_lb = float(rs["log_base"].item())
                d_b = math.sqrt((l_lb - r_lb) ** 2 + 1e-6)
                log_min_b = 0.5 * (l_lb + r_lb - d_b)
                log_max_b = 0.5 * (l_lb + r_lb + d_b)
                l_nr = float(ls["n_rels"].item())
                r_nr = float(rs["n_rels"].item())
                d_nr = math.sqrt((l_nr - r_nr) ** 2 + 1e-6)
                min_nr = max(0.0, 0.5 * (l_nr + r_nr - d_nr))
                max_nr = max(0.0, 0.5 * (l_nr + r_nr + d_nr))
                tot_rels = max(2.0, l_nr + r_nr)
                nlp = max(0.0, float(ls["n_local_preds"].item()) + float(rs["n_local_preds"].item()))
                l_w = float(ls["width"].item())
                r_w = float(rs["width"].item())
                d_w = math.sqrt((l_w - r_w) ** 2 + 1e-6)
                min_w = max(0.0, 0.5 * (l_w + r_w - d_w))
                max_w = max(0.0, 0.5 * (l_w + r_w + d_w))
                merged_w = min(2048.0, l_w + r_w)
                n_ecs = max(0.0, float(st["n_distinct_ecs"]))
                cm_item = {
                    "st": st,
                    "l_lb": l_lb,
                    "r_lb": r_lb,
                    "log_max_b": log_max_b,
                    "log_non_null": float(st["log_non_null"]),
                    "inv_tot_rels": 1.0 / tot_rels,
                    "stat_4_5": torch.tensor([log_min_b, log_max_b], dtype=dtype, device=device),
                    "stat_12_16": torch.tensor([
                        float(st["pk_fk_frac"]),
                        math.log1p(n_ecs),
                        math.log1p(min_nr),
                        math.log1p(max_nr),
                        math.log1p(tot_rels),
                    ], dtype=dtype, device=device),
                    "stat_19_24": torch.tensor([
                        math.log1p(nlp),
                        math.log1p(min_w),
                        math.log1p(max_w),
                        b_tpch,
                        b_tpcds,
                        b_job,
                    ], dtype=dtype, device=device),
                    "merged_log_base": torch.tensor(log_max_b, dtype=dtype, device=device),
                    "merged_n_rels": torch.tensor(l_nr + r_nr, dtype=dtype, device=device),
                    "merged_n_local_preds": torch.tensor(nlp, dtype=dtype, device=device),
                    "merged_width": torch.tensor(merged_w, dtype=dtype, device=device),
                    "static_ew": torch.tensor(float(st["ew_sum"]), dtype=dtype, device=device),
                    "static_lkd": torch.tensor(float(st["log_key_dom"]), dtype=dtype, device=device),
                }
                fcache[ck] = cm_item
                return cm_item

            def _dyn_ew_lkd(cm_item: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
                if edge_weights is None:
                    return cm_item["static_ew"], cm_item["static_lkd"]
                st = cm_item["st"]
                if st["pred_cnt"] == 0:
                    ew_s = cm_item["static_ew"]
                else:
                    ew_s = None
                    for ek, n_p in st["cross_edges"]:
                        w_e = edge_weights.get(ek)
                        term = (w_e * n_p) if w_e is not None else (one_s_l * n_p)
                        ew_s = term if ew_s is None else (ew_s + term)
                    assert ew_s is not None
                if not st["ec_entries"]:
                    return ew_s, cm_item["static_lkd"]
                lkd = None
                for lndv, eks in st["ec_entries"]:
                    if len(eks) == 1:
                        w_e = edge_weights.get(eks[0])
                        term = (w_e.clamp(min=0.1, max=2.0) * lndv) if w_e is not None else (one_s_l * lndv)
                    else:
                        ws = [edge_weights.get(ek, one_s_l) for ek in eks]
                        term = torch.stack(ws).mean().clamp(min=0.1, max=2.0) * lndv
                    lkd = term if lkd is None else (lkd + term)
                assert lkd is not None
                return ew_s, lkd

            for lvl_nodes in levels:
                k_n = len(lvl_nodes)
                if k_n == 1:
                    cur = lvl_nodes[0]
                    assert cur.outer is not None and cur.inner is not None
                    ls = memo[tuple(sorted(cur.outer.aliases))]
                    rs = memo[tuple(sorted(cur.inner.aliases))]
                    cm_i = _get_cut_meta(cur, ls, rs)
                    ew_s, lkd_s = _dyn_ew_lkd(cm_i)

                    llc, lrc = ls["log_rows"], rs["log_rows"]
                    log_min_c, log_max_c = _sminmax(llc, lrc)
                    log_sel_l = (llc - cm_i["l_lb"]).clamp(-20.0, 5.0)
                    log_sel_r = (lrc - cm_i["r_lb"]).clamp(-20.0, 5.0)
                    log_sel_min, log_sel_max = _sminmax(log_sel_l, log_sel_r)
                    log_anchor = F.softplus(llc + lrc + cm_i["log_non_null"] - lkd_s, beta=2.0).clamp(max=22.0)
                    key_vs_base = (lkd_s - cm_i["log_max_b"]).clamp(-15.0, 15.0)
                    log_corr_gap = (log_min_c - log_anchor).clamp(-15.0, 15.0)

                    feats = torch.cat([
                        torch.stack([llc + lrc, (log_max_c - log_min_c).clamp(min=0.0), log_min_c, log_max_c]),
                        cm_i["stat_4_5"],
                        torch.stack([log_sel_min, log_sel_max, log_anchor, log_corr_gap, lkd_s, key_vs_base]),
                        cm_i["stat_12_16"],
                        torch.stack([torch.log1p(ew_s.clamp(min=0.0)), ew_s * cm_i["inv_tot_rels"]]),
                        cm_i["stat_19_24"],
                    ], dim=-1)
                    log_out, rows_out = self.forward_step(feats, log_anchor)
                    key = tuple(sorted(cur.aliases))
                    memo[key] = {
                        "log_rows": log_out,
                        "rows": rows_out,
                        "log_base": cm_i["merged_log_base"],
                        "n_rels": cm_i["merged_n_rels"],
                        "n_local_preds": cm_i["merged_n_local_preds"],
                        "width": cm_i["merged_width"],
                        "feats": feats,
                        "log_anchor": log_anchor,
                        "edge_weight_between": ew_s,
                        "log_key_dom": lkd_s,
                    }
                else:
                    cms: list[dict[str, Any]] = []
                    ll_list: list[torch.Tensor] = []
                    lr_list: list[torch.Tensor] = []
                    ew_list: list[torch.Tensor] = []
                    lkd_list: list[torch.Tensor] = []
                    for cur in lvl_nodes:
                        assert cur.outer is not None and cur.inner is not None
                        ls = memo[tuple(sorted(cur.outer.aliases))]
                        rs = memo[tuple(sorted(cur.inner.aliases))]
                        cm_i = _get_cut_meta(cur, ls, rs)
                        ew_s, lkd_s = _dyn_ew_lkd(cm_i)
                        cms.append(cm_i)
                        ll_list.append(ls["log_rows"])
                        lr_list.append(rs["log_rows"])
                        ew_list.append(ew_s)
                        lkd_list.append(lkd_s)

                    llc = torch.stack(ll_list)
                    lrc = torch.stack(lr_list)
                    ew_v = torch.stack(ew_list)
                    lkd_v = torch.stack(lkd_list)
                    l_lb_v = torch.tensor([c["l_lb"] for c in cms], dtype=dtype, device=device)
                    r_lb_v = torch.tensor([c["r_lb"] for c in cms], dtype=dtype, device=device)
                    lnn_v = torch.tensor([c["log_non_null"] for c in cms], dtype=dtype, device=device)
                    lmb_v = torch.tensor([c["log_max_b"] for c in cms], dtype=dtype, device=device)
                    itr_v = torch.tensor([c["inv_tot_rels"] for c in cms], dtype=dtype, device=device)

                    log_min_c, log_max_c = _sminmax(llc, lrc)
                    log_sel_l = (llc - l_lb_v).clamp(-20.0, 5.0)
                    log_sel_r = (lrc - r_lb_v).clamp(-20.0, 5.0)
                    log_sel_min, log_sel_max = _sminmax(log_sel_l, log_sel_r)
                    log_anchor_b = F.softplus(llc + lrc + lnn_v - lkd_v, beta=2.0).clamp(max=22.0)
                    key_vs_base = (lkd_v - lmb_v).clamp(-15.0, 15.0)
                    log_corr_gap = (log_min_c - log_anchor_b).clamp(-15.0, 15.0)

                    feats_b = torch.cat([
                        torch.stack([llc + lrc, (log_max_c - log_min_c).clamp(min=0.0), log_min_c, log_max_c], dim=-1),
                        torch.stack([c["stat_4_5"] for c in cms], dim=0),
                        torch.stack([log_sel_min, log_sel_max, log_anchor_b, log_corr_gap, lkd_v, key_vs_base], dim=-1),
                        torch.stack([c["stat_12_16"] for c in cms], dim=0),
                        torch.stack([torch.log1p(ew_v.clamp(min=0.0)), ew_v * itr_v], dim=-1),
                        torch.stack([c["stat_19_24"] for c in cms], dim=0),
                    ], dim=-1)
                    log_out_b, rows_out_b = self.forward_step(feats_b, log_anchor_b)
                    lo_u = log_out_b.unbind(0)
                    ro_u = rows_out_b.unbind(0)
                    ft_u = feats_b.unbind(0)
                    la_u = log_anchor_b.unbind(0)
                    for i, cur in enumerate(lvl_nodes):
                        cm_i = cms[i]
                        key = tuple(sorted(cur.aliases))
                        memo[key] = {
                            "log_rows": lo_u[i],
                            "rows": ro_u[i],
                            "log_base": cm_i["merged_log_base"],
                            "n_rels": cm_i["merged_n_rels"],
                            "n_local_preds": cm_i["merged_n_local_preds"],
                            "width": cm_i["merged_width"],
                            "feats": ft_u[i],
                            "log_anchor": la_u[i],
                            "edge_weight_between": ew_list[i],
                            "log_key_dom": lkd_list[i],
                        }
            return memo

        for lvl_nodes in levels:
            k_n = len(lvl_nodes)
            if k_n == 1:
                cur = lvl_nodes[0]
                assert cur.outer is not None and cur.inner is not None
                ls = memo[tuple(sorted(cur.outer.aliases))]
                rs = memo[tuple(sorted(cur.inner.aliases))]
                l_idx = [alias_to_idx[a] for a in cur.outer.aliases]
                r_idx = [alias_to_idx[a] for a in cur.inner.aliases]
                cut = graph.cut_join_domain_stats(
                    l_idx, r_idx, edge_weights=edge_weights, dtype=dtype, device=device,
                )
                feats, log_anchor = build_join_step_features(
                    log_left_card=ls["log_rows"],
                    log_right_card=rs["log_rows"],
                    log_left_base=ls["log_base"],
                    log_right_base=rs["log_base"],
                    n_left_rels=ls["n_rels"],
                    n_right_rels=rs["n_rels"],
                    edge_weight_between=cut["ew_sum"],
                    n_local_preds=ls["n_local_preds"] + rs["n_local_preds"],
                    left_width=ls["width"],
                    right_width=rs["width"],
                    bench=graph.bench,
                    log_key_dom=cut["log_key_dom"],
                    log_non_null=cut["log_non_null"],
                    pk_fk_frac=cut["pk_fk_frac"],
                    n_distinct_ecs=cut["n_distinct_ecs"],
                )
                log_out, rows_out = self.forward_step(feats, log_anchor)
                key = tuple(sorted(cur.aliases))
                memo[key] = {
                    "log_rows": log_out,
                    "rows": rows_out,
                    "log_base": _smax(ls["log_base"], rs["log_base"]),
                    "n_rels": ls["n_rels"] + rs["n_rels"],
                    "n_local_preds": ls["n_local_preds"] + rs["n_local_preds"],
                    "width": (ls["width"] + rs["width"]).clamp(max=2048.0),
                    "feats": feats,
                    "log_anchor": log_anchor,
                    "edge_weight_between": cut["ew_sum"],
                    "log_key_dom": cut["log_key_dom"],
                }
            else:
                ls_list: list[dict[str, torch.Tensor]] = []
                rs_list: list[dict[str, torch.Tensor]] = []
                cuts: list[dict[str, torch.Tensor]] = []
                for cur in lvl_nodes:
                    assert cur.outer is not None and cur.inner is not None
                    ls_list.append(memo[tuple(sorted(cur.outer.aliases))])
                    rs_list.append(memo[tuple(sorted(cur.inner.aliases))])
                    l_idx = [alias_to_idx[a] for a in cur.outer.aliases]
                    r_idx = [alias_to_idx[a] for a in cur.inner.aliases]
                    cuts.append(
                        graph.cut_join_domain_stats(
                            l_idx, r_idx, edge_weights=edge_weights, dtype=dtype, device=device,
                        )
                    )
                l_lr = torch.stack([s["log_rows"] for s in ls_list])
                r_lr = torch.stack([s["log_rows"] for s in rs_list])
                l_lb = torch.stack([s["log_base"] for s in ls_list])
                r_lb = torch.stack([s["log_base"] for s in rs_list])
                l_nr = torch.stack([s["n_rels"] for s in ls_list])
                r_nr = torch.stack([s["n_rels"] for s in rs_list])
                ew_v = torch.stack([c["ew_sum"] for c in cuts])
                nlp_v = torch.stack([ls_list[i]["n_local_preds"] + rs_list[i]["n_local_preds"] for i in range(k_n)])
                l_w = torch.stack([s["width"] for s in ls_list])
                r_w = torch.stack([s["width"] for s in rs_list])
                lkd_v = torch.stack([c["log_key_dom"] for c in cuts])
                lnn_v = torch.stack([c["log_non_null"] for c in cuts])
                pkf_v = torch.stack([c["pk_fk_frac"] for c in cuts])
                necs_v = torch.stack([c["n_distinct_ecs"] for c in cuts])

                feats_b, log_anchor_b = build_join_step_features(
                    log_left_card=l_lr,
                    log_right_card=r_lr,
                    log_left_base=l_lb,
                    log_right_base=r_lb,
                    n_left_rels=l_nr,
                    n_right_rels=r_nr,
                    edge_weight_between=ew_v,
                    n_local_preds=nlp_v,
                    left_width=l_w,
                    right_width=r_w,
                    bench=graph.bench,
                    log_key_dom=lkd_v,
                    log_non_null=lnn_v,
                    pk_fk_frac=pkf_v,
                    n_distinct_ecs=necs_v,
                )
                log_out_b, rows_out_b = self.forward_step(feats_b, log_anchor_b)
                merged_lb_b = _smax(l_lb, r_lb)
                merged_nr_b = l_nr + r_nr
                merged_w_b = (l_w + r_w).clamp(max=2048.0)

                lo_u = log_out_b.unbind(0)
                ro_u = rows_out_b.unbind(0)
                lb_u = merged_lb_b.unbind(0)
                nr_u = merged_nr_b.unbind(0)
                nlp_u = nlp_v.unbind(0)
                mw_u = merged_w_b.unbind(0)
                ft_u = feats_b.unbind(0)
                la_u = log_anchor_b.unbind(0)
                for i, cur in enumerate(lvl_nodes):
                    key = tuple(sorted(cur.aliases))
                    memo[key] = {
                        "log_rows": lo_u[i],
                        "rows": ro_u[i],
                        "log_base": lb_u[i],
                        "n_rels": nr_u[i],
                        "n_local_preds": nlp_u[i],
                        "width": mw_u[i],
                        "feats": ft_u[i],
                        "log_anchor": la_u[i],
                        "edge_weight_between": cuts[i]["ew_sum"],
                        "log_key_dom": cuts[i]["log_key_dom"],
                    }

        return memo

    @torch.no_grad()
    def predict_all_connected_subsets(
        self,
        graph: QueryGraph,
        *,
        scan_rows_override: dict[str, float] | None = None,
        max_subset_size: int | None = None,
    ) -> dict[tuple[str, ...], float]:
        """自底向上按子集大小整批动态规划预测连接图所有连通子集 S (|S| >= 2) 的基数。"""
        self.eval()
        dtype = self.feat_mean.dtype
        device = self.feat_mean.device
        n = graph.n
        if n < 2:
            return {}
        max_k = n if max_subset_size is None else min(n, int(max_subset_size))

        adj: list[int] = [0] * n
        for u, v in graph.predicates:
            adj[u] |= (1 << v)
            adj[v] |= (1 << u)

        # 位掩码状态（纯 float 存储，避免为每个二分拆分构造零散标量张量）
        # tuple: (log_rows, log_base, n_rels, n_local_preds, width)
        dp: dict[int, tuple[float, float, float, float, float]] = {}
        for i, alias in enumerate(graph.relations):
            rows = float(scan_rows_override[alias]) if (scan_rows_override and alias in scan_rows_override) else float(graph.rows.get(alias, graph.base_rows.get(alias, 1000.0)))
            base = float(graph.base_rows.get(alias, max(1.0, rows)))
            width = float(graph.widths.get(alias, 64.0))
            dp[1 << i] = (
                math.log1p(max(0.0, rows)),
                math.log1p(max(1.0, base)),
                1.0,
                float(len(graph.local_predicates.get(alias, []))),
                max(4.0, width),
            )

        # 按子集大小 2..max_k 枚举连通子集，每层汇总全部二分拆分一次批量前向
        by_size: dict[int, list[int]] = {1: [1 << i for i in range(n)]}
        results: dict[tuple[str, ...], float] = {}

        for sz in range(2, max_k + 1):
            cur_masks: set[int] = set()
            for prev_mask in by_size[sz - 1]:
                nbr = 0
                tmp = prev_mask
                while tmp:
                    lsb = tmp & -tmp
                    idx = lsb.bit_length() - 1
                    nbr |= adj[idx]
                    tmp ^= lsb
                nbr &= ~prev_mask
                while nbr:
                    lsb = nbr & -nbr
                    cur_masks.add(prev_mask | lsb)
                    nbr ^= lsb
            by_size[sz] = sorted(cur_masks)

            # 收集本层所有连通二分拆分
            mask_ranges: list[tuple[int, int, int, tuple[float, float, float, float]]] = []
            b_ll: list[float] = []
            b_lr: list[float] = []
            b_bl: list[float] = []
            b_br: list[float] = []
            b_nrl: list[float] = []
            b_nrr: list[float] = []
            b_ew: list[float] = []
            b_nlp: list[float] = []
            b_wl: list[float] = []
            b_wr: list[float] = []
            b_lkd: list[float] = []
            b_lnn: list[float] = []
            b_pkf: list[float] = []
            b_necs: list[float] = []

            for mask in by_size[sz]:
                start_i = len(b_ll)
                first_meta: tuple[float, float, float, float] | None = None
                sub = (mask - 1) & mask
                while sub > 0:
                    comp = mask ^ sub
                    if sub < comp and sub in dp and comp in dp:
                        st = graph.cut_static_info(sub, comp)
                        if st["n_distinct_ecs"] > 0.0:
                            ls = dp[sub]
                            rs = dp[comp]
                            b_ll.append(ls[0])
                            b_lr.append(rs[0])
                            b_bl.append(ls[1])
                            b_br.append(rs[1])
                            b_nrl.append(ls[2])
                            b_nrr.append(rs[2])
                            b_ew.append(st["ew_sum"])
                            b_nlp.append(ls[3] + rs[3])
                            b_wl.append(ls[4])
                            b_wr.append(rs[4])
                            b_lkd.append(st["log_key_dom"])
                            b_lnn.append(st["log_non_null"])
                            b_pkf.append(st["pk_fk_frac"])
                            b_necs.append(st["n_distinct_ecs"])
                            if first_meta is None:
                                lb_m = 0.5 * (ls[1] + rs[1] + math.sqrt((ls[1] - rs[1]) ** 2 + 1e-6))
                                first_meta = (
                                    lb_m,
                                    ls[2] + rs[2],
                                    ls[3] + rs[3],
                                    min(2048.0, ls[4] + rs[4]),
                                )
                    sub = (sub - 1) & mask
                end_i = len(b_ll)
                if end_i > start_i and first_meta is not None:
                    mask_ranges.append((mask, start_i, end_i, first_meta))

            if not b_ll:
                continue

            feats_b, log_anchor_b = build_join_step_features(
                log_left_card=torch.tensor(b_ll, dtype=dtype, device=device),
                log_right_card=torch.tensor(b_lr, dtype=dtype, device=device),
                log_left_base=torch.tensor(b_bl, dtype=dtype, device=device),
                log_right_base=torch.tensor(b_br, dtype=dtype, device=device),
                n_left_rels=torch.tensor(b_nrl, dtype=dtype, device=device),
                n_right_rels=torch.tensor(b_nrr, dtype=dtype, device=device),
                edge_weight_between=torch.tensor(b_ew, dtype=dtype, device=device),
                n_local_preds=torch.tensor(b_nlp, dtype=dtype, device=device),
                left_width=torch.tensor(b_wl, dtype=dtype, device=device),
                right_width=torch.tensor(b_wr, dtype=dtype, device=device),
                bench=graph.bench,
                log_key_dom=torch.tensor(b_lkd, dtype=dtype, device=device),
                log_non_null=torch.tensor(b_lnn, dtype=dtype, device=device),
                pk_fk_frac=torch.tensor(b_pkf, dtype=dtype, device=device),
                n_distinct_ecs=torch.tensor(b_necs, dtype=dtype, device=device),
            )
            log_out_b, _ = self.forward_step(feats_b, log_anchor_b)
            log_out_list = log_out_b.tolist()

            for mask, start_i, end_i, (lb_m, nr_m, nlp_m, w_m) in mask_ranges:
                slice_preds = log_out_list[start_i:end_i]
                if len(slice_preds) == 1:
                    med_log = float(slice_preds[0])
                else:
                    slice_preds.sort()
                    mid = len(slice_preds) // 2
                    med_log = float(slice_preds[mid]) if (len(slice_preds) & 1) else 0.5 * (slice_preds[mid - 1] + slice_preds[mid])
                dp[mask] = (med_log, lb_m, nr_m, nlp_m, w_m)
                aliases = tuple(sorted(graph.relations[i] for i in range(n) if mask & (1 << i)))
                results[aliases] = max(1.0, float(math.expm1(med_log)))

        return results

    def save_checkpoint(self, path: str | Path, metadata: dict[str, Any] | None = None) -> None:
        payload = {
            "schema": "ggqo.stage8.cardinality-estimator.v1",
            "in_features": self.in_features,
            "hidden_dim": self.hidden_dim,
            "max_log_shift": self.max_log_shift,
            "feature_names": list(CARD_FEATURE_NAMES),
            "state_dict": self.state_dict(),
            "metadata": metadata or {},
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, p)

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        *,
        map_location: str | torch.device = "cpu",
    ) -> tuple["DiffCardinalityEstimator", dict[str, Any]]:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(
            in_features=int(ckpt.get("in_features", NUM_CARD_FEATURES)),
            hidden_dim=int(ckpt.get("hidden_dim", 48)),
            max_log_shift=float(ckpt.get("max_log_shift", 10.0)),
            dropout=0.0,
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model, dict(ckpt.get("metadata", {}))


# =============================================================================
# 阶段 8 步骤 8.4：联合连续表示 -> 可微基数估计器 -> 阶段 6 代价模型 全链路桥接（§5.6）
# =============================================================================


def evaluate_continuous_plan(
    graph: QueryGraph,
    state: ContinuousPlanState,
    estimator: DiffCardinalityEstimator,
    cost_model: Any,
    *,
    temperature: float = 1.0,
    pinned_threshold_mib: float = 0.0,
    single_gpu_multipass: bool = False,
    detach_cardinality: bool = False,
    hard: bool = False,
    use_residual: bool = True,
    limits: DecodeLimits | None = DecodeLimits(),
    tree_style: str = "bushy",
    sample: bool = False,
    rng: np.random.Generator | None = None,
    workers_override: int | None = None,
) -> dict[str, Any]:
    """全链路可微求值：ContinuousPlanState(φ) -> DiffCardinalityEstimator(ĉ(φ)) -> GreyBoxHeteroCostModel(T̂(φ))。

    - 当 detach_cardinality=False 时，梯度同时包含直接代价梯度与经基数估计器反传的间接梯度；
    - 当 detach_cardinality=True  时，截断基数梯度，仅保留固定基数下的直接代价梯度；
    - 当 hard=True 时，对离散化后的 0/1 计划执行精确显存复核（verify_discrete_memory）与能力掩码校验。
    """
    sol = state.to_solution(temperature=temperature, sample=sample, rng=rng)
    if workers_override is not None:
        from .representation import worker_one_hot
        sol = type(sol)(
            adjacency=sol.adjacency,
            device=sol.device,
            algo_gpu=sol.algo_gpu,
            algo_cpu=sol.algo_cpu,
            direction=sol.direction,
            residency=sol.residency,
            parallel=worker_one_hot(int(workers_override)),
            fusion=sol.fusion,
            join_device=sol.join_device,
            join_direction=sol.join_direction,
            join_algo_gpu=sol.join_algo_gpu,
            join_algo_cpu=sol.join_algo_cpu,
            preagg_device=sol.preagg_device,
        )
    from .representation import decode_binary_plan
    dplan = decode_binary_plan(
        graph,
        sol,
        limits=limits,
        tree_style=tree_style,
        enforce_masks=True,
        enforce_cache_mask=True,
        check_device_map=hard,
    )
    rel = state.relaxed(temperature=temperature, sample=False, need_tree_mask=False)
    dtype = state.edge_logits.dtype
    device = state.edge_logits.device
    zero = torch.zeros((), dtype=dtype, device=device)

    def _t(v: float) -> torch.Tensor:
        return torch.tensor(float(v), dtype=dtype, device=device)

    # 1. 构造可微边权重映射（将 Kirchhoff Matrix-Tree 边边缘概率直接接入连接特征 X(φ)）
    # 对树边使用 Straight-Through (前向=1, 反向=∂p_e/∂s_e)，对环上非树边使用 0.5 + 0.5*p_e，
    # 使结构变量 s_e 变化平滑驱动 X(φ) 与 ĉ(φ)。
    # 当查询图本身无环（m == n - 1，全桥边 p_e ≡ 1, ∂p_e/∂s_e ≡ 0）或结构冻结/hard 模式时，
    # 基数仅依赖当前树拓扑且对 φ 梯度精确为 0，直接复用无梯度拓扑缓存跳过重复 MLP 前反传。
    alias_to_idx = graph._alias_to_idx
    one_s = torch.ones((), dtype=dtype, device=device)
    est_frozen = (not estimator.training) and (not any(p.requires_grad for p in estimator.parameters()))
    can_use_static_card = est_frozen and (hard or state.m <= max(0, state.n - 1))
    need_card_grad = (not hard) and (not detach_cardinality) and (
        (not est_frozen) or (state.edge_logits.requires_grad and state.m > max(0, state.n - 1))
    )

    if can_use_static_card:
        # 拓扑结构指纹（忽略设备/算法/方向，因为基数估计对左右对称）
        def _topo_sig(nd: JoinTreeNode) -> Any:
            if nd.is_leaf:
                return nd.aliases[0]
            assert nd.outer is not None and nd.inner is not None
            a_s = _topo_sig(nd.outer)
            b_s = _topo_sig(nd.inner)
            return (a_s, b_s) if nd.outer.aliases <= nd.inner.aliases else (b_s, a_s)

        topo_key = (id(estimator), str(dtype), str(device), _topo_sig(dplan.root))
        tcache = getattr(graph, "_static_card_memo_cache", None)
        if tcache is None:
            tcache = {}
            graph._static_card_memo_cache = tcache
        card_memo = tcache.get(topo_key)
        if card_memo is None:
            with torch.no_grad():
                card_memo = estimator.predict_join_node(graph, dplan.root, edge_weights=None)
            tcache[topo_key] = card_memo
    else:
        edge_weights: dict[tuple[int, int], torch.Tensor] = {}
        tree_set = {
            tuple(sorted((alias_to_idx[a], alias_to_idx[b])))
            for a, b in dplan.tree_edges
        }
        edge_probs_u = rel["edge_probs"].unbind(0) if state.m > 0 else ()
        for k, ek in enumerate(state.edges):
            if hard:
                edge_weights[ek] = one_s
            elif ek in tree_set:
                ep_k = edge_probs_u[k]
                edge_weights[ek] = one_s + (ep_k - ep_k.detach())
            else:
                edge_weights[ek] = 0.5 + 0.5 * edge_probs_u[k]
        # 2. 递归计算基数估计 ĉ(φ)（当估计器冻结且无需对边权反传时直接 no_grad 省去计算图构建）
        if need_card_grad:
            card_memo = estimator.predict_join_node(graph, dplan.root, edge_weights=edge_weights)
        else:
            with torch.no_grad():
                card_memo = estimator.predict_join_node(graph, dplan.root, edge_weights=edge_weights)

    if hard:
        scan_q = (rel["scan_q"] >= 0.5).to(dtype=dtype) * state.scan_gpu_mask
        join_q = (rel["join_q"] >= 0.5).to(dtype=dtype)
        join_b = (rel["join_b"] >= 0.5).to(dtype=dtype)
        res_r = (rel["residency_r"] >= 0.5).to(dtype=dtype) * state.residency_cache_mask
        fus_f = (rel["fusion_f"] >= 0.5).to(dtype=dtype)
        preagg_q = _t(1.0 if dplan.preagg_device == "gpu" else 0.0)
        w_val = _t(float(dplan.workers))
        par_prob_pos = _t(1.0 if dplan.workers > 0 else 0.0)
    else:
        scan_q = rel["scan_q"]
        join_q = rel["join_q"]
        join_b = rel["join_b"]
        res_r = rel["residency_r"]
        fus_f = rel["fusion_f"]
        preagg_q = rel["preagg_q"]
        if workers_override is not None:
            w_val = _t(float(workers_override))
            par_prob_pos = _t(1.0 if int(workers_override) > 0 else 0.0)
        else:
            w_val = rel["expected_workers"]
            par_prob_pos = rel["parallel_probs"][1:].sum() if rel["parallel_probs"].numel() > 1 else zero

    # 3. 向量化后序求值整棵计划树（共享并行加速因子、合并重复 GPU/CPU/NL 分支，精简 autograd 图）
    TUPLE_HDR = 24.0
    hw = cost_model.hw
    scan_cfg = hw["scan"]
    join_cfg = hw["join"]
    ops_cfg = hw["operators"]
    pcie_cfg = hw["pcie"]
    mem_cfg = hw["memory"]
    par_cfg = hw["parallel"]
    base_vram = _t(float(mem_cfg["base_mib"]))
    hard_build_bytes: list[float] = []

    par_A = float(par_cfg["par_A"])
    par_b = float(par_cfg["par_b"])
    const_w = hard or (workers_override is not None)
    if const_w:
        w_f = max(0.0, float(dplan.workers if hard else int(workers_override)))
        speedup_val: float | torch.Tensor = 1.0 + par_A * (1.0 - math.exp(-par_b * w_f))
        inv_speedup: float | torch.Tensor = 1.0 / speedup_val
        gpu_scan_startup_w: float | torch.Tensor = float(scan_cfg["gpu_scan_startup_ms"]) + w_f * float(ops_cfg["gpu_worker_setup_ms"])
        gpu_join_startup_w: float | torch.Tensor = float(join_cfg["gpu_join_startup_ms"]) + w_f * float(ops_cfg["gpu_worker_setup_ms"])
        has_w_val: float | torch.Tensor = w_f / (w_f + 1e-4)
    else:
        w_clamped = w_val.clamp(min=0.0)
        speedup_val = 1.0 + par_A * (1.0 - torch.exp(-par_b * w_clamped))
        inv_speedup = 1.0 / speedup_val
        gpu_scan_startup_w = float(scan_cfg["gpu_scan_startup_ms"]) + w_clamped * float(ops_cfg["gpu_worker_setup_ms"])
        gpu_join_startup_w = float(join_cfg["gpu_join_startup_ms"]) + w_clamped * float(ops_cfg["gpu_worker_setup_ms"])
        has_w_val = w_clamped / (w_clamped + 1e-4)

    cache_factor = float(scan_cfg["cache_factor"])
    one_m_cf = 1.0 - cache_factor
    cpu_scan_startup = float(scan_cfg["cpu_scan_startup_ms"])
    cpu_bw = float(scan_cfg["cpu_bw_b_per_ms"])
    cpu_row_ms = float(scan_cfg["cpu_ms_per_row"])
    gpu_bw = float(scan_cfg["gpu_bw_b_per_ms"])
    gpu_row_ms = float(scan_cfg["gpu_ms_per_row"])
    idx_probe_ms = float(scan_cfg["idx_probe_ms"])
    idx_row_rate = max(float(scan_cfg["idx_row_ms"]), cpu_row_ms)
    kds_row_ms = float(scan_cfg["kds_d2h_ms_per_row"])
    kds_byte_ms = float(scan_cfg["kds_d2h_ms_per_byte"])

    cpu_join_startup = float(join_cfg["cpu_join_startup_ms"])
    cpu_build_rate = float(join_cfg["cpu_join_build_ms_per_b"])
    cpu_probe_rate = float(join_cfg["cpu_join_probe_ms_per_b"])
    cpu_mat_rate = float(join_cfg["cpu_mat_ms_per_b"])
    gpu_build_rate = float(mem_cfg["managed_ms_per_b"]) if (pinned_threshold_mib <= 0.0) else float(join_cfg["gpu_join_build_ms_per_b"])
    gpu_probe_rate = float(join_cfg["gpu_join_probe_ms_per_b"])
    gpu_mat_rate = float(join_cfg["gpu_mat_ms_per_b"])
    cpu_merge_rate = float(join_cfg["cpu_merge_ms_per_b"])
    mat_write_rate = float(join_cfg["mat_write_ms_per_b"])
    nl_pair_rate = float(join_cfg["mat_read_ms_per_row"]) + float(join_cfg["nl_qual_ms_per_pair"])

    sort_rlogr = float(ops_cfg["cpu_sort_ms_per_rlogr"])
    sort_b_rate = float(ops_cfg["cpu_sort_ms_per_b"])
    agg_cpu_row = float(ops_cfg["cpu_agg_ms_per_row"])
    agg_cpu_grp = float(ops_cfg["cpu_agg_ms_per_group"])
    agg_gpu_row = float(ops_cfg["gpu_preagg_ms_per_row"])
    agg_gpu_grp = float(ops_cfg["gpu_preagg_ms_per_group"])
    gather_startup = float(ops_cfg["gather_startup_ms"])
    gather_b_rate = float(ops_cfg["gather_ms_per_b"])
    gpu_worker_setup = float(ops_cfg["gpu_worker_setup_ms"])

    h2d_inv_bw = 1.0 / float(pcie_cfg["h2d_b_per_ms"])
    d2h_inv_bw = 1.0 / float(pcie_cfg["d2h_b_per_ms"])
    dma_startup = float(pcie_cfg["dma_startup_ms"])
    sw_eps = 1e-6
    sw_root_eps = 1e-3
    sw_inv_denom = 1.0 / (math.sqrt(1.0 + sw_eps) - sw_root_eps)

    def _smax_t(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        eps = 1e-5 * (a.abs() + b.abs()) + 1e-6
        d = a - b
        return 0.5 * (a + b + torch.sqrt(d * d + eps * eps))

    def _sw_t(qu: torch.Tensor, qv: torch.Tensor) -> torch.Tensor:
        d = qu - qv
        return (torch.sqrt(d * d + sw_eps) - sw_root_eps) * sw_inv_denom

    def _kds_d2h_t(r: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return b * d2h_inv_bw + (r * kds_row_ms + b * kds_byte_ms) * inv_speedup

    # 3a. 预缓存静态扫描工作量与当前树拓扑索引张量（消除每步 18 次 stack 与 6 次 tensor 重建）
    sc_cache = getattr(graph, "_leaf_scan_work_cache", None)
    if sc_cache is None:
        sc_cache = {}
        graph._leaf_scan_work_cache = sc_cache
    sc_key = (id(hw), str(dtype), str(device))
    sc_per_rel = sc_cache.get(sc_key)
    if sc_per_rel is None:
        br_all = [max(0.0, float(graph.base_rows.get(a, graph.rows.get(a, 1000.0)))) for a in graph.relations]
        sw_all = [max(0.0, float(graph.scan_row_bytes.get(a, graph.widths.get(a, 64.0)))) for a in graph.relations]
        br_t = torch.tensor(br_all, dtype=dtype, device=device)
        sw_t = torch.tensor(sw_all, dtype=dtype, device=device)
        bytes_all = br_t * (sw_t + TUPLE_HDR)
        cpu_work_all = _smax_t(bytes_all / cpu_bw, br_t * cpu_row_ms)
        gpu_work_all = _smax_t(bytes_all / gpu_bw, br_t * gpu_row_ms)
        sc_per_rel = (bytes_all, cpu_work_all, gpu_work_all)
        sc_cache[sc_key] = sc_per_rel
    bytes_all_t, cpu_work_all_t, gpu_work_all_t = sc_per_rel

    def _tree_topo_key(nd: JoinTreeNode) -> Any:
        if nd.is_leaf:
            return nd.rel_idx
        assert nd.outer is not None and nd.inner is not None
        return (nd.join_idx, nd.direction_swapped, _tree_topo_key(nd.outer), _tree_topo_key(nd.inner))

    tm_cache = getattr(graph, "_eval_tree_meta_cache", None)
    if tm_cache is None:
        tm_cache = {}
        graph._eval_tree_meta_cache = tm_cache
    tm_key = (id(hw), str(dtype), str(device), state.n_joins, _tree_topo_key(dplan.root))
    tmeta = tm_cache.get(tm_key)
    if tmeta is None:
        nodes_init = list(dplan.root.iter_postorder())
        n_nodes_i = len(nodes_init)
        n2p = {id(nd): p for p, nd in enumerate(nodes_init)}
        leaf_pos_l: list[int] = []
        join_pos_l: list[int] = []
        leaf_rel_l: list[int] = []
        node_keys_l: list[tuple[str, ...]] = []
        for p, nd in enumerate(nodes_init):
            node_keys_l.append(nd.aliases if len(nd.aliases) == 1 else tuple(sorted(nd.aliases)))
            if nd.is_leaf:
                assert nd.rel_idx is not None
                leaf_pos_l.append(p)
                leaf_rel_l.append(nd.rel_idx)
            else:
                join_pos_l.append(p)

        j_slot_l: list[int] = []
        lo_pos_l: list[int] = []
        ri_pos_l: list[int] = []
        cl_pos_l: list[int] = []
        cr_pos_l: list[int] = []
        swap_fl: list[float] = []
        lo_idx_l: list[float] = []
        ri_idx_l: list[float] = []
        lo_fan_l: list[float] = []
        ri_fan_l: list[float] = []

        for jc, p in enumerate(join_pos_l):
            nd = nodes_init[p]
            assert nd.outer is not None and nd.inner is not None
            j_slot_l.append(
                nd.join_idx
                if (nd.join_idx is not None and 0 <= nd.join_idx < state.n_joins)
                else min(jc, max(0, state.n_joins - 1))
            )
            lo_p = n2p[id(nd.outer)]
            ri_p = n2p[id(nd.inner)]
            lo_pos_l.append(lo_p)
            ri_pos_l.append(ri_p)
            if nd.direction_swapped:
                cl_pos_l.append(ri_p)
                cr_pos_l.append(lo_p)
                swap_fl.append(1.0)
            else:
                cl_pos_l.append(lo_p)
                cr_pos_l.append(ri_p)
                swap_fl.append(0.0)
            outer_idxs = [alias_to_idx[a] for a in nd.outer.aliases]
            inner_idxs = [alias_to_idx[a] for a in nd.inner.aliases]
            lo_fan = graph.inner_leaf_index_fanout(inner_idxs, nd.outer.rel_idx) if (nd.outer.is_leaf and nd.outer.rel_idx is not None) else None
            ri_fan = graph.inner_leaf_index_fanout(outer_idxs, nd.inner.rel_idx) if (nd.inner.is_leaf and nd.inner.rel_idx is not None) else None
            lo_idx_l.append(1.0 if lo_fan is not None else 0.0)
            ri_idx_l.append(1.0 if ri_fan is not None else 0.0)
            lo_fan_l.append(float(lo_fan) if lo_fan is not None else 1.0)
            ri_fan_l.append(float(ri_fan) if ri_fan is not None else 1.0)

        leaf_rel_t = torch.tensor(leaf_rel_l, dtype=torch.long, device=device)
        leaf_pos_t = torch.tensor(leaf_pos_l, dtype=torch.long, device=device)
        join_pos_t = torch.tensor(join_pos_l, dtype=torch.long, device=device)
        j_slot_t = torch.tensor(j_slot_l, dtype=torch.long, device=device)
        lo_pos_t = torch.tensor(lo_pos_l, dtype=torch.long, device=device)
        ri_pos_t = torch.tensor(ri_pos_l, dtype=torch.long, device=device)
        cl_pos_t = torch.tensor(cl_pos_l, dtype=torch.long, device=device)
        cr_pos_t = torch.tensor(cr_pos_l, dtype=torch.long, device=device)
        n_jt = len(join_pos_l)

        tmeta = {
            "n_nodes": n_nodes_i,
            "n_leaves": len(leaf_pos_l),
            "n_joins_tree": n_jt,
            "node_keys": tuple(node_keys_l),
            "leaf_positions": leaf_pos_l,
            "join_positions": join_pos_l,
            "lo_pos_list": lo_pos_l,
            "cl_pos_list": cl_pos_l,
            "cr_pos_list": cr_pos_l,
            "leaf_rel_t": leaf_rel_t,
            "leaf_pos_t": leaf_pos_t,
            "join_pos_t": join_pos_t,
            "j_slot_t": j_slot_t,
            "lo_pos_t": lo_pos_t,
            "ri_pos_t": ri_pos_t,
            "cl_pos_t": cl_pos_t,
            "cr_pos_t": cr_pos_t,
            "zeros_nodes": torch.zeros((n_nodes_i,), dtype=dtype, device=device),
            "zeros_j": torch.zeros((n_jt,), dtype=dtype, device=device),
            "leaf_bytes_sum": bytes_all_t[leaf_rel_t].sum(),
            "cpu_scan_work_v": cpu_work_all_t[leaf_rel_t],
            "gpu_scan_work_v": gpu_work_all_t[leaf_rel_t],
            "swap_t": torch.tensor(swap_fl, dtype=dtype, device=device),
            "ri_idx_ok_t": torch.tensor(ri_idx_l, dtype=dtype, device=device),
            "ri_fan_t": torch.tensor(ri_fan_l, dtype=dtype, device=device),
            "canon_l_idx_t": torch.tensor([ri_idx_l[k] if swap_fl[k] > 0.5 else lo_idx_l[k] for k in range(n_jt)], dtype=dtype, device=device),
            "canon_r_idx_t": torch.tensor([lo_idx_l[k] if swap_fl[k] > 0.5 else ri_idx_l[k] for k in range(n_jt)], dtype=dtype, device=device),
            "canon_l_fan_t": torch.tensor([ri_fan_l[k] if swap_fl[k] > 0.5 else lo_fan_l[k] for k in range(n_jt)], dtype=dtype, device=device),
            "canon_r_fan_t": torch.tensor([lo_fan_l[k] if swap_fl[k] > 0.5 else ri_fan_l[k] for k in range(n_jt)], dtype=dtype, device=device),
            "static_all_width": torch.stack([card_memo[k]["width"].detach() for k in node_keys_l]),
        }
        tm_cache[tm_key] = tmeta

    n_nodes = tmeta["n_nodes"]
    n_leaves = tmeta["n_leaves"]
    n_joins_tree = tmeta["n_joins_tree"]
    node_keys = tmeta["node_keys"]
    leaf_pos_t = tmeta["leaf_pos_t"]
    join_pos_t = tmeta["join_pos_t"]
    zeros_nodes = tmeta["zeros_nodes"]

    # 整棵树只需一次 torch.stack(all_rows)（all_width 直接复用静态缓存）
    if detach_cardinality:
        all_rows = torch.stack([card_memo[k]["rows"].detach() for k in node_keys])
    else:
        all_rows = torch.stack([card_memo[k]["rows"] for k in node_keys])
    all_width = tmeta["static_all_width"]

    if hard:
        nodes = list(dplan.root.iter_postorder())
        leaf_positions = tmeta["leaf_positions"]
        join_positions = tmeta["join_positions"]
        leaf_q_v = torch.tensor([1.0 if nodes[p].device == "gpu" else 0.0 for p in leaf_positions], dtype=dtype, device=device)
        leaf_r_v = torch.tensor([1.0 if nodes[p].residency == "cached" else 0.0 for p in leaf_positions], dtype=dtype, device=device)
    else:
        leaf_rel_t = tmeta["leaf_rel_t"]
        leaf_q_v = scan_q[leaf_rel_t]
        leaf_r_v = res_r[leaf_rel_t]

    cache_scale_v = 1.0 - leaf_r_v * one_m_cf
    t_cpu_scan_v = cpu_scan_startup + (tmeta["cpu_scan_work_v"] * cache_scale_v) * inv_speedup
    t_gpu_scan_v = gpu_scan_startup_w + tmeta["gpu_scan_work_v"] * cache_scale_v
    leaf_t_scan_v = (1.0 - leaf_q_v) * t_cpu_scan_v + leaf_q_v * t_gpu_scan_v

    total_op_ms = leaf_t_scan_v.sum()
    if can_use_static_card and (not hard) and state.edge_logits.requires_grad and state.m > 0:
        total_op_ms = total_op_ms + 0.0 * rel["edge_probs"].sum()
    total_xfer_ms = zero
    total_multipass_ms = zero
    tot_scan_bytes = tmeta["leaf_bytes_sum"]
    tot_build_bytes = zero
    tot_probe_bytes = zero
    tot_d2h_bytes = zero
    tot_nl_pairs = zero
    max_loops_t = one_s
    sum_width = all_width.sum()
    n_width = n_nodes
    sum_q = leaf_q_v.sum()
    n_q = n_leaves
    exp_switches = zero
    sum_f_eff = zero
    n_edges_eval = 0

    # 3b. 批量求值全部内部连接算子（纯张量 gather/scatter，零 Python 循环与零重复 stack）
    if n_joins_tree > 0:
        if hard:
            j_q_v = torch.tensor([1.0 if nodes[p].device == "gpu" else 0.0 for p in join_positions], dtype=dtype, device=device)
            j_f_v = torch.tensor([1.0 if nodes[p].fused_with_outer else 0.0 for p in join_positions], dtype=dtype, device=device)
            hard_algo_idxs = [{"hash": 0, "merge": 1, "nestloop": 2}.get(nodes[p].algorithm or "hash", 0) for p in join_positions]
            j_p_cpu_v = F.one_hot(torch.tensor(hard_algo_idxs, device=device), num_classes=3).to(dtype=dtype)
        else:
            j_slot_t = tmeta["j_slot_t"]
            j_q_v = join_q[j_slot_t]
            j_b_v = join_b[j_slot_t]
            j_f_v = fus_f[j_slot_t]
            j_p_cpu_v = rel["algo_cpu_probs"][j_slot_t]

        all_q = zeros_nodes.scatter(0, leaf_pos_t, leaf_q_v).scatter(0, join_pos_t, j_q_v)
        all_r_leaf = zeros_nodes.scatter(0, leaf_pos_t, leaf_r_v)
        all_scan_ms = zeros_nodes.scatter(0, leaf_pos_t, leaf_t_scan_v)

        lo_pos_t = tmeta["lo_pos_t"]
        ri_pos_t = tmeta["ri_pos_t"]
        j_rows_v = all_rows[join_pos_t]
        j_width_v = all_width[join_pos_t]
        lo_rows_v = all_rows[lo_pos_t]
        ri_rows_v = all_rows[ri_pos_t]
        lo_width_v = all_width[lo_pos_t]
        ri_width_v = all_width[ri_pos_t]
        lo_q_v = all_q[lo_pos_t]
        ri_q_v = all_q[ri_pos_t]
        lo_r_leaf_v = all_r_leaf[lo_pos_t]
        ri_r_leaf_v = all_r_leaf[ri_pos_t]

        b_l_v = lo_rows_v * (lo_width_v + TUPLE_HDR)
        b_r_v = ri_rows_v * (ri_width_v + TUPLE_HDR)
        b_out_v = j_rows_v * (j_width_v + TUPLE_HDR)

        if hard:
            r_outer_v, r_inner_v = lo_rows_v, ri_rows_v
            w_outer_v, w_inner_v = lo_width_v, ri_width_v
            b_probe_v, b_build_v = b_l_v, b_r_v
            q_outer_v, q_inner_v = lo_q_v, ri_q_v
            inner_scan_ms_v = all_scan_ms[ri_pos_t]
            f_l_uv_v = j_f_v
            f_r_uv_v = tmeta["zeros_j"]
            can_idx_v = tmeta["ri_idx_ok_t"]
            fanout_v = tmeta["ri_fan_t"]
        else:
            cl_pos_t = tmeta["cl_pos_t"]
            cr_pos_t = tmeta["cr_pos_t"]
            cl_rows_v = all_rows[cl_pos_t]
            cr_rows_v = all_rows[cr_pos_t]
            cl_width_v = all_width[cl_pos_t]
            cr_width_v = all_width[cr_pos_t]
            cl_q_v = all_q[cl_pos_t]
            cr_q_v = all_q[cr_pos_t]
            cl_scan_ms_v = all_scan_ms[cl_pos_t]
            cr_scan_ms_v = all_scan_ms[cr_pos_t]

            b_cl_v = cl_rows_v * (cl_width_v + TUPLE_HDR)
            b_cr_v = cr_rows_v * (cr_width_v + TUPLE_HDR)
            one_m_b = 1.0 - j_b_v
            r_outer_v = one_m_b * cl_rows_v + j_b_v * cr_rows_v
            r_inner_v = one_m_b * cr_rows_v + j_b_v * cl_rows_v
            w_outer_v = one_m_b * cl_width_v + j_b_v * cr_width_v
            w_inner_v = one_m_b * cr_width_v + j_b_v * cl_width_v
            b_probe_v = one_m_b * b_cl_v + j_b_v * b_cr_v
            b_build_v = one_m_b * b_cr_v + j_b_v * b_cl_v
            q_outer_v = one_m_b * cl_q_v + j_b_v * cr_q_v
            q_inner_v = one_m_b * cr_q_v + j_b_v * cl_q_v
            inner_scan_ms_v = one_m_b * cr_scan_ms_v + j_b_v * cl_scan_ms_v

            swap_t = tmeta["swap_t"]
            f_l_uv_v = (swap_t * j_b_v + (1.0 - swap_t) * one_m_b) * j_f_v
            f_r_uv_v = (swap_t * one_m_b + (1.0 - swap_t) * j_b_v) * j_f_v
            can_idx_v = one_m_b * tmeta["canon_r_idx_t"] + j_b_v * tmeta["canon_l_idx_t"]
            fanout_v = one_m_b * tmeta["canon_r_fan_t"] + j_b_v * tmeta["canon_l_fan_t"]

        # 直接向量化计算白盒连接算子（严格对齐 costmodel.py 公式）
        f_eff_v = j_f_v * q_outer_v * j_q_v
        t_gpu_hash_v = (
            (1.0 - f_eff_v) * gpu_join_startup_w
            + b_build_v * gpu_build_rate
            + b_probe_v * gpu_probe_rate
            + b_out_v * gpu_mat_rate
        )
        t_cpu_hash_v = cpu_join_startup + (
            b_build_v * cpu_build_rate + b_probe_v * cpu_probe_rate + b_out_v * cpu_mat_rate
        ) * inv_speedup

        r_sort_both = torch.cat([r_outer_v, r_inner_v])
        w_sort_both = torch.cat([w_outer_v, w_inner_v])
        b_sort_both = r_sort_both * (w_sort_both + TUPLE_HDR)
        t_sort_both = _smax_t(r_sort_both * torch.log1p(r_sort_both) * sort_rlogr, b_sort_both * sort_b_rate) * inv_speedup
        t_sort_out_v, t_sort_in_v = t_sort_both.split(n_joins_tree)
        t_cpu_merge_v = t_sort_out_v + t_sort_in_v + (b_probe_v + b_build_v + b_out_v) * (cpu_merge_rate * inv_speedup)

        r_match_v = torch.maximum(fanout_v, (j_rows_v / r_outer_v.clamp(min=1.0)).clamp(min=0.05))
        r_match_v = torch.minimum(r_match_v, r_inner_v.clamp(min=1.0))
        t_nl_idx_v = r_outer_v * (idx_probe_ms + r_match_v * idx_row_rate) * inv_speedup
        t_nl_mat_v = (b_build_v * mat_write_rate + r_outer_v * r_inner_v * nl_pair_rate) * inv_speedup

        idx_prob_v = can_idx_v * (1.0 - q_inner_v)
        t_cpu_nl_v = idx_prob_v * t_nl_idx_v + (1.0 - idx_prob_v) * t_nl_mat_v
        t_cpu_v = j_p_cpu_v[:, 0] * t_cpu_hash_v + j_p_cpu_v[:, 1] * t_cpu_merge_v + j_p_cpu_v[:, 2] * t_cpu_nl_v
        one_m_jq = 1.0 - j_q_v
        t_join_v = j_q_v * t_gpu_hash_v + one_m_jq * t_cpu_v
        nl_weight_v = one_m_jq * j_p_cpu_v[:, 2]
        total_op_ms = total_op_ms + (t_join_v - (nl_weight_v * idx_prob_v) * inner_scan_ms_v).sum()

        # 累计阶段 6 残差汇总特征
        tot_build_bytes = b_build_v.sum()
        tot_probe_bytes = b_probe_v.sum()
        tot_nl_pairs = (nl_weight_v * (1.0 - idx_prob_v) * r_outer_v * r_inner_v).sum()
        for lv in (1.0 + nl_weight_v * r_outer_v).unbind(0):
            max_loops_t = _smax_t(max_loops_t, lv)
        sum_q = sum_q + j_q_v.sum()
        n_q += n_joins_tree
        sum_f_eff = f_eff_v.sum()
        n_edges_eval = 2 * n_joins_tree

        j_q_pair = torch.cat([j_q_v, j_q_v])
        child_q_pair = torch.cat([lo_q_v, ri_q_v])
        exp_switches = _sw_t(child_q_pair, j_q_pair).sum()
        tot_d2h_bytes = (lo_q_v * one_m_jq * b_l_v + ri_q_v * one_m_jq * b_r_v).sum()

        # 积木 2 & 3：外侧/内侧跨设备传输与 KDS 解包（一次 [2*n_joins] 向量计算）
        b_both = torch.cat([b_l_v, b_r_v])
        r_both = torch.cat([lo_rows_v, ri_rows_v])
        f_both = torch.cat([f_l_uv_v, f_r_uv_v])
        res_both = torch.cat([lo_r_leaf_v, ri_r_leaf_v])
        dq_pair = j_q_pair - child_q_pair
        sw_h2d = _sw_t(torch.zeros_like(dq_pair), F.relu(dq_pair))
        sw_d2h = _sw_t(torch.zeros_like(dq_pair), F.relu(-dq_pair))
        t_h2d_both = (b_both * h2d_inv_bw + dma_startup) * (1.0 - res_both)
        t_d2h_both = dma_startup + _kds_d2h_t(r_both, b_both)
        f_eff_both = f_both * child_q_pair * j_q_pair
        total_xfer_ms = ((sw_h2d * t_h2d_both + sw_d2h * t_d2h_both) * (1.0 - f_eff_both)).sum()

        # 积木 4：构建侧显存工作集（MiB）与路径相关峰值显存时间线（scatter + cumsum 精确匹配后序遍历）
        build_mib_v = (b_build_v * 1.8) / float(1 << 20)
        post_delta_v = zeros_nodes.scatter(0, join_pos_t, j_q_v * build_mib_v)
        timeline_t = torch.cat([
            base_vram.unsqueeze(0),
            base_vram + torch.cumsum(post_delta_v, dim=0) + all_q * 64.0,
        ])

        if hard:
            for k in range(n_joins_tree):
                if float(j_q_v[k].item()) >= 0.5:
                    hard_build_bytes.append(float(b_build_v[k].detach().item()))

        if pinned_threshold_mib > 0.0:
            leaf_t_scan_u = leaf_t_scan_v.unbind(0)
            pos_cost_ms: list[torch.Tensor] = [zero] * n_nodes
            for k, pos in enumerate(tmeta["leaf_positions"]):
                pos_cost_ms[pos] = leaf_t_scan_u[k]
            t_join_u = t_join_v.unbind(0)
            j_b_u_pin = j_b_v.unbind(0) if not hard else ()
            lo_pos_list = tmeta["lo_pos_list"]
            cl_pos_list = tmeta["cl_pos_list"]
            cr_pos_list = tmeta["cr_pos_list"]
            t_outer_list: list[torch.Tensor] = []
            for k, pos in enumerate(tmeta["join_positions"]):
                if hard:
                    t_out_k = pos_cost_ms[lo_pos_list[k]]
                else:
                    bk = j_b_u_pin[k]
                    t_out_k = (1.0 - bk) * pos_cost_ms[cl_pos_list[k]] + bk * pos_cost_ms[cr_pos_list[k]]
                t_outer_list.append(t_out_k)
                pos_cost_ms[pos] = t_out_k + t_join_u[k]
            total_multipass_ms = cost_model.pinned_multipass_ms(
                build_mibs=build_mib_v,
                outer_ms=torch.stack(t_outer_list),
                q_join=j_q_v,
                pinned_threshold_mib=pinned_threshold_mib,
            ).sum()
        root_q = all_q[-1]
        root_r_leaf = all_r_leaf[-1]
    else:
        timeline_t = torch.cat([
            base_vram.unsqueeze(0),
            base_vram + leaf_q_v * 64.0,
        ])
        root_q = leaf_q_v[-1]
        root_r_leaf = leaf_r_v[-1]

    root_rows = all_rows[-1]
    root_width = all_width[-1]
    root_bytes = root_rows * (root_width + TUPLE_HDR)

    # 顶层预聚合 / 最终 GPU->CPU 边界回传解包 + Gather 并行协调
    if graph.has_aggregation:
        out_rows = (root_rows * 0.05).clamp(min=1.0, max=1000.0)
        out_bytes = out_rows * (root_width + TUPLE_HDR)
        f_agg = preagg_q * root_q
        t_agg_cpu = (root_rows * agg_cpu_row + out_rows * agg_cpu_grp) * inv_speedup
        t_agg_gpu = (
            (1.0 - f_agg) * gpu_scan_startup_w
            + root_rows * agg_gpu_row
            + out_rows * agg_gpu_grp
            + preagg_q * _kds_d2h_t(out_rows, out_bytes)
        )
        t_agg = (1.0 - preagg_q) * t_agg_cpu + preagg_q * t_agg_gpu

        dq_root = preagg_q - root_q
        sw_h2d_r = _sw_t(zero, F.relu(dq_root))
        sw_d2h_r = _sw_t(zero, F.relu(-dq_root))
        t_h2d_r = (root_bytes * h2d_inv_bw + dma_startup) * (1.0 - root_r_leaf)
        t_d2h_r = dma_startup + _kds_d2h_t(root_rows, root_bytes)
        x_root = (sw_h2d_r * t_h2d_r + sw_d2h_r * t_d2h_r) * (1.0 - f_agg * root_q * preagg_q)

        total_op_ms = total_op_ms + t_agg
        total_xfer_ms = total_xfer_ms + x_root
        tot_d2h_bytes = tot_d2h_bytes + preagg_q * out_bytes + root_q * (1.0 - preagg_q) * root_bytes
        sum_q = sum_q + preagg_q
        n_q += 1
        exp_switches = exp_switches + _sw_t(root_q, preagg_q)
        sum_f_eff = sum_f_eff + f_agg
        n_edges_eval += 1
    else:
        t_final_d2h = root_q * _kds_d2h_t(root_rows, root_bytes)
        total_xfer_ms = total_xfer_ms + t_final_d2h
        tot_d2h_bytes = tot_d2h_bytes + root_q * root_bytes

    t_gather = par_prob_pos * has_w_val * (gather_startup + w_val * gpu_worker_setup + root_bytes * gather_b_rate)
    total_op_ms = total_op_ms + t_gather

    peak_vram = cost_model.peak_vram_mib(timeline_t, hard=hard)
    if pinned_threshold_mib > 0.0:
        mem_pen = zero
    else:
        mem_pen, _conf = cost_model.mem_barrier_ms(peak_vram, conformal=False)
    white_ms = (total_op_ms + total_xfer_ms + total_multipass_ms + mem_pen).clamp(min=1e-4)

    # 对齐 costmodel.py:L1550-L1568 的 14 维计划汇总特征，接入阶段 6 冻结 513 参数残差 MLP
    n_ops_eff = max(1, n_q)
    avg_width = sum_width / max(1, n_width)
    mean_q = sum_q / n_ops_eff
    mean_f = sum_f_eff / max(1, n_edges_eval)
    vram_ratio = peak_vram / float(mem_cfg["vram_cap_mib"])
    w_ratio = w_val / max(1.0, float(cost_model.hw["parallel"]["max_workers"]))
    conc_rho = one_s

    raw_feats = torch.stack([
        torch.log1p(tot_scan_bytes.clamp(min=0.0)),
        torch.log1p(tot_build_bytes.clamp(min=0.0)),
        torch.log1p(tot_probe_bytes.clamp(min=0.0)),
        torch.log1p(tot_d2h_bytes.clamp(min=0.0)),
        torch.log1p(tot_nl_pairs.clamp(min=0.0)),
        torch.log1p(max_loops_t.clamp(min=0.0)),
        torch.log1p(white_ms.clamp(min=0.0)),
        torch.log1p(avg_width.clamp(min=0.0)),
        mean_q,
        exp_switches / n_ops_eff,
        mean_f,
        vram_ratio,
        w_ratio,
        conc_rho,
    ])
    if use_residual and hasattr(cost_model, "feat_std") and hasattr(cost_model, "feat_mean"):
        # 对齐阶段 6 训练期恒定零方差特征（如 EXPLAIN 融合后的 mean_f），避免除极小 std 触发残差饱和
        aligned_feats = torch.where(cost_model.feat_std < 1e-3, cost_model.feat_mean, raw_feats)
        total_ms = cost_model.forward(white_ms, aligned_feats)
    else:
        total_ms = cost_model.forward(white_ms, raw_feats) if use_residual else white_ms
    residual_delta = (total_ms / white_ms) - 1.0

    out: dict[str, Any] = {
        "total_ms": total_ms,
        "white_ms": white_ms,
        "residual_delta": residual_delta,
        "op_ms": total_op_ms,
        "xfer_ms": total_xfer_ms,
        "multipass_ms": total_multipass_ms,
        "mem_barrier_ms": mem_pen,
        "peak_vram_mib": peak_vram,
        "plan_features": raw_feats,
        "root_pred_rows": root_rows,
        "discrete_plan": dplan,
        "relaxed": rel,
        "card_memo": card_memo,
    }
    if hard:
        out["discrete_memory_check"] = cost_model.verify_discrete_memory(
            timeline_mibs=[float(v) for v in timeline_t.detach().tolist()],
            gpu_join_build_bytes=hard_build_bytes,
            pinned_threshold_mib=pinned_threshold_mib,
            single_gpu_multipass=single_gpu_multipass,
        )
    return out


def evaluate_discrete_plan(
    graph: QueryGraph,
    dplan: DiscretePlan,
    estimator: DiffCardinalityEstimator,
    cost_model: Any,
    *,
    pinned_threshold_mib: float | None = None,
    single_gpu_multipass: bool = False,
    use_residual: bool = True,
    card_cache: dict[tuple[str, ...], float] | None = None,
) -> dict[str, Any]:
    """对任意合法 DiscretePlan 做无梯度纯浮点高速硬求值（与 evaluate_continuous_plan(hard=True) 数值精确对齐）。

    支持传入由 estimator.predict_all_connected_subsets(graph) 预计算的 card_cache，加速离散局部精化与穷举参照。
    """
    pin_mib = float(dplan.pinned_threshold_mib if pinned_threshold_mib is None else pinned_threshold_mib)
    hw = cost_model.hw
    scan_cfg = hw["scan"]
    join_cfg = hw["join"]
    ops_cfg = hw["operators"]
    pcie_cfg = hw["pcie"]
    mem_cfg = hw["memory"]
    par_cfg = hw["parallel"]
    pin_cfg = mem_cfg["pinned"]

    w_val = max(0.0, float(dplan.workers))
    par_prob_pos = 1.0 if dplan.workers > 0 else 0.0
    speedup = 1.0 + float(par_cfg["par_A"]) * (1.0 - math.exp(-float(par_cfg["par_b"]) * w_val))
    preagg_q = 1.0 if dplan.preagg_device == "gpu" else 0.0

    TUPLE_HDR = 24.0
    gpu_scan_startup = float(scan_cfg["gpu_scan_startup_ms"])
    gpu_worker_setup = float(ops_cfg["gpu_worker_setup_ms"])
    cpu_scan_startup = float(scan_cfg["cpu_scan_startup_ms"])
    cpu_bw = float(scan_cfg["cpu_bw_b_per_ms"])
    cpu_row_ms = float(scan_cfg["cpu_ms_per_row"])
    gpu_bw = float(scan_cfg["gpu_bw_b_per_ms"])
    gpu_row_ms = float(scan_cfg["gpu_ms_per_row"])
    cache_factor = float(scan_cfg["cache_factor"])
    idx_probe_ms = float(scan_cfg["idx_probe_ms"])
    idx_row_rate = max(float(scan_cfg["idx_row_ms"]), cpu_row_ms)
    kds_row_ms = float(scan_cfg["kds_d2h_ms_per_row"])
    kds_byte_ms = float(scan_cfg["kds_d2h_ms_per_byte"])

    cpu_j_start = float(join_cfg["cpu_join_startup_ms"])
    cpu_j_build = float(join_cfg["cpu_join_build_ms_per_b"])
    cpu_j_probe = float(join_cfg["cpu_join_probe_ms_per_b"])
    cpu_j_mat = float(join_cfg["cpu_mat_ms_per_b"])
    gpu_j_start = float(join_cfg["gpu_join_startup_ms"])
    gpu_j_build = float(mem_cfg["managed_ms_per_b"]) if pin_mib <= 0.0 else float(join_cfg["gpu_join_build_ms_per_b"])
    gpu_j_probe = float(join_cfg["gpu_join_probe_ms_per_b"])
    gpu_j_mat = float(join_cfg["gpu_mat_ms_per_b"])
    cpu_merge_b = float(join_cfg["cpu_merge_ms_per_b"])
    mat_write_b = float(join_cfg["mat_write_ms_per_b"])
    mat_read_r = float(join_cfg["mat_read_ms_per_row"])
    nl_qual_p = float(join_cfg["nl_qual_ms_per_pair"])

    sort_rlogr = float(ops_cfg["cpu_sort_ms_per_rlogr"])
    sort_b = float(ops_cfg["cpu_sort_ms_per_b"])
    cpu_agg_r = float(ops_cfg["cpu_agg_ms_per_row"])
    cpu_agg_g = float(ops_cfg["cpu_agg_ms_per_group"])
    gpu_agg_r = float(ops_cfg["gpu_preagg_ms_per_row"])
    gpu_agg_g = float(ops_cfg["gpu_preagg_ms_per_group"])
    gather_start = float(ops_cfg["gather_startup_ms"])
    gather_b = float(ops_cfg["gather_ms_per_b"])

    h2d_bw = float(pcie_cfg["h2d_b_per_ms"])
    d2h_bw = float(pcie_cfg["d2h_b_per_ms"])
    dma_start = float(pcie_cfg["dma_startup_ms"])
    base_vram = float(mem_cfg["base_mib"])
    vram_cap = float(mem_cfg["vram_cap_mib"])
    lambda_oom = float(mem_cfg["lambda_oom"])

    pin_part = max(float(pin_cfg["min_partition_mib"]), 1.0)
    pin_ng = max(1, int(pin_cfg["n_gpus"]))
    pin_m_eff = pin_part * pin_ng
    pin_tau = float(pin_cfg["tau_step_mib"])
    pin_max_j = int(pin_cfg["max_passes_J"])
    pin_h2d_fac = float(pin_cfg["staging_h2d_overhead_factor"])

    def _smax_f(a: float, b: float) -> float:
        eps = 1e-5 * (abs(a) + abs(b)) + 1e-6
        return 0.5 * (a + b + math.hypot(a - b, eps))

    def _kds_d2h(r: float, b: float) -> float:
        return (b / d2h_bw) + (r * kds_row_ms + b * kds_byte_ms) / speedup

    def _xfer(b: float, r: float, q_u: float, q_v: float, f_uv: float, res_u: float) -> float:
        if q_u == q_v:
            return 0.0
        if q_v > q_u:
            return ((b / h2d_bw) + dma_start) * (1.0 - res_u)
        return dma_start + _kds_d2h(r, b)

    def _sort_ms(r: float, w: float) -> float:
        b = r * (w + TUPLE_HDR)
        return _smax_f(r * math.log1p(r) * sort_rlogr, b * sort_b) / speedup

    def _pinned_mp(build_mib: float, outer_ms: float) -> float:
        if pin_mib <= 0.0 or build_mib <= 0.0:
            return 0.0
        z_tr = (build_mib - pin_mib) / max(1.0, 0.25 * pin_mib)
        trig = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z_tr))))
        extra = 0.0
        for jj in range(1, pin_max_j + 1):
            zj = (build_mib - jj * pin_m_eff) / pin_tau
            extra += 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, zj))))
        staging = (build_mib * (1024.0 ** 2) / h2d_bw) * pin_h2d_fac
        return trig * extra * (outer_ms + staging)

    card_floats: dict[tuple[str, ...], tuple[float, float]] = {}
    if card_cache is None:
        with torch.no_grad():
            cmemo = estimator.predict_join_node(graph, dplan.root)
        for k, v in cmemo.items():
            card_floats[k] = (max(1.0, float(v["rows"].item())), max(4.0, float(v["width"].item())))
    else:
        def _fill_f(node: JoinTreeNode) -> tuple[float, float]:
            key = tuple(sorted(node.aliases))
            if node.is_leaf:
                a = node.aliases[0]
                rv = max(1.0, float(graph.rows.get(a, graph.base_rows.get(a, 1.0))))
                wv = max(4.0, float(graph.widths.get(a, 32.0)))
                card_floats[key] = (rv, wv)
                return rv, wv
            assert node.outer is not None and node.inner is not None
            _, wl = _fill_f(node.outer)
            _, wr = _fill_f(node.inner)
            if key in card_cache:
                rv = max(1.0, float(card_cache[key]))
                wv = min(512.0, wl + wr)
                card_floats[key] = (rv, wv)
                return rv, wv
            with torch.no_grad():
                sub = estimator.predict_join_node(graph, node)
            for sk, sv in sub.items():
                card_floats[sk] = (max(1.0, float(sv["rows"].item())), max(4.0, float(sv["width"].item())))
            return card_floats[key]

        _fill_f(dplan.root)

    total_op_ms = 0.0
    total_xfer_ms = 0.0
    total_multipass_ms = 0.0
    vram_timeline: list[float] = [base_vram]
    active_build_vram = 0.0
    hard_build_bytes: list[float] = []

    tot_scan_bytes = 0.0
    tot_build_bytes = 0.0
    tot_probe_bytes = 0.0
    tot_d2h_bytes = 0.0
    tot_nl_pairs = 0.0
    max_loops_f = 1.0
    sum_width = 0.0
    n_width = 0
    sum_q = 0.0
    n_q = 0
    exp_switches = 0.0
    sum_f_eff = 0.0
    n_edges_eval = 0

    def eval_node_f(node: JoinTreeNode) -> tuple[float, float, float, float, float, float]:
        # returns (rows, width, q, r_leaf, cost_ms, scan_ms)
        nonlocal total_op_ms, total_xfer_ms, total_multipass_ms, active_build_vram
        nonlocal tot_scan_bytes, tot_build_bytes, tot_probe_bytes, tot_d2h_bytes, tot_nl_pairs
        nonlocal max_loops_f, sum_width, n_width, sum_q, n_q, exp_switches, sum_f_eff, n_edges_eval
        key = tuple(sorted(node.aliases))
        rows, width = card_floats[key]

        if node.is_leaf:
            alias = node.aliases[0]
            q_i = 1.0 if node.device == "gpu" else 0.0
            r_i = 1.0 if node.residency == "cached" else 0.0
            base_r = max(0.0, float(graph.base_rows.get(alias, rows)))
            scan_w = max(0.0, float(graph.scan_row_bytes.get(alias, width)))
            b_scan = base_r * (scan_w + TUPLE_HDR)
            c_scale = 1.0 - r_i * (1.0 - cache_factor)
            if q_i > 0.5:
                t_scan = (gpu_scan_startup + w_val * gpu_worker_setup) + c_scale * _smax_f(b_scan / gpu_bw, base_r * gpu_row_ms)
            else:
                t_scan = cpu_scan_startup + (_smax_f(b_scan / cpu_bw, base_r * cpu_row_ms) * c_scale) / speedup
            total_op_ms += t_scan
            tot_scan_bytes += b_scan
            sum_width += width
            n_width += 1
            sum_q += q_i
            n_q += 1
            vram_timeline.append(base_vram + active_build_vram + q_i * 64.0)
            return rows, width, q_i, r_i, t_scan, t_scan

        assert node.outer is not None and node.inner is not None
        r_outer, w_outer, q_outer, rl_outer, t_outer_ms, _ = eval_node_f(node.outer)
        r_inner, w_inner, q_inner, rl_inner, _, inner_scan_ms = eval_node_f(node.inner)

        q_j = 1.0 if node.device == "gpu" else 0.0
        f_j = 1.0 if node.fused_with_outer else 0.0
        f_eff = f_j * q_outer * q_j
        b_probe = r_outer * (w_outer + TUPLE_HDR)
        b_build = r_inner * (w_inner + TUPLE_HDR)
        b_out = rows * (width + TUPLE_HDR)

        algo_name = node.algorithm or "hash"
        idx_used = 0.0
        nl_weight = 0.0
        if q_j > 0.5:
            t_join = (
                (1.0 - f_eff) * (gpu_j_start + w_val * gpu_worker_setup)
                + b_build * gpu_j_build
                + b_probe * gpu_j_probe
                + b_out * gpu_j_mat
            )
        elif algo_name == "merge":
            t_join = _sort_ms(r_outer, w_outer) + _sort_ms(r_inner, w_inner) + (b_probe + b_build + b_out) * cpu_merge_b / speedup
        elif algo_name == "nestloop":
            nl_weight = 1.0
            outer_idxs = [graph.alias_index(a) for a in node.outer.aliases]
            ri_fan = (
                graph.inner_leaf_index_fanout(outer_idxs, node.inner.rel_idx)
                if (node.inner.is_leaf and node.inner.rel_idx is not None and q_inner < 0.5)
                else None
            )
            if ri_fan is not None:
                r_match = min(max(ri_fan, max(0.05, rows / max(1.0, r_outer))), max(1.0, r_inner))
                t_join = r_outer * (idx_probe_ms + r_match * idx_row_rate) / speedup
                idx_used = 1.0
            else:
                t_join = (b_build * mat_write_b + r_outer * r_inner * (mat_read_r + nl_qual_p)) / speedup
        else:
            t_join = cpu_j_start + (b_build * cpu_j_build + b_probe * cpu_j_probe + b_out * cpu_j_mat) / speedup

        total_op_ms += t_join - idx_used * inner_scan_ms
        tot_build_bytes += b_build
        tot_probe_bytes += b_probe
        tot_nl_pairs += nl_weight * (1.0 - idx_used) * r_outer * r_inner
        max_loops_f = _smax_f(max_loops_f, 1.0 + nl_weight * r_outer)
        sum_width += width
        n_width += 1
        sum_q += q_j
        n_q += 1
        sum_f_eff += f_eff
        n_edges_eval += 2
        if q_outer != q_j:
            exp_switches += 1.0
            if q_outer > q_j:
                tot_d2h_bytes += b_probe
        if q_inner != q_j:
            exp_switches += 1.0
            if q_inner > q_j:
                tot_d2h_bytes += b_build

        total_xfer_ms += _xfer(b_probe, r_outer, q_outer, q_j, f_j, rl_outer)
        total_xfer_ms += _xfer(b_build, r_inner, q_inner, q_j, 0.0, rl_inner)

        build_mib = (b_build * 1.8) / float(1 << 20)
        if q_j > 0.5:
            active_build_vram += build_mib
            hard_build_bytes.append(b_build)
            if pin_mib > 0.0:
                total_multipass_ms += _pinned_mp(build_mib, t_outer_ms)
        vram_timeline.append(base_vram + active_build_vram + q_j * 64.0)

        return rows, width, q_j, 0.0, t_outer_ms + t_join, 0.0

    r_root, w_root, q_root, rl_root, _, _ = eval_node_f(dplan.root)

    if graph.has_aggregation:
        out_rows = min(1000.0, max(1.0, r_root * 0.05))
        out_bytes = out_rows * (w_root + TUPLE_HDR)
        root_bytes = r_root * (w_root + TUPLE_HDR)
        f_agg = preagg_q * q_root
        if preagg_q > 0.5:
            t_agg = (
                (1.0 - f_agg) * (gpu_scan_startup + w_val * gpu_worker_setup)
                + r_root * gpu_agg_r
                + out_rows * gpu_agg_g
                + _kds_d2h(out_rows, out_bytes)
            )
        else:
            t_agg = (r_root * cpu_agg_r + out_rows * cpu_agg_g) / speedup
        total_op_ms += t_agg
        total_xfer_ms += _xfer(root_bytes, r_root, q_root, preagg_q, f_agg, rl_root)
        tot_d2h_bytes += preagg_q * out_bytes + q_root * (1.0 - preagg_q) * root_bytes
        sum_q += preagg_q
        n_q += 1
        if q_root != preagg_q:
            exp_switches += 1.0
        sum_f_eff += f_agg
        n_edges_eval += 1
    else:
        if q_root > 0.5:
            root_bytes = r_root * (w_root + TUPLE_HDR)
            total_xfer_ms += _kds_d2h(r_root, root_bytes)
            tot_d2h_bytes += root_bytes

    if par_prob_pos > 0.0:
        has_w = w_val / (w_val + 1e-4)
        total_op_ms += has_w * (gather_start + w_val * gpu_worker_setup + r_root * (w_root + TUPLE_HDR) * gather_b)

    peak_vram = max(vram_timeline)
    mem_pen = 0.0 if pin_mib > 0.0 else (lambda_oom * max(0.0, peak_vram - vram_cap) ** 2)
    white_ms = max(1e-4, total_op_ms + total_xfer_ms + total_multipass_ms + mem_pen)

    if use_residual and bool(getattr(cost_model, "use_residual", False)):
        n_ops_eff = max(1, n_q)
        avg_width = sum_width / max(1, n_width)
        mean_q = sum_q / n_ops_eff
        mean_f = sum_f_eff / max(1, n_edges_eval)
        vram_ratio = peak_vram / vram_cap
        w_ratio = w_val / max(1.0, float(par_cfg["max_workers"]))
        raw_list = [
            math.log1p(max(0.0, tot_scan_bytes)),
            math.log1p(max(0.0, tot_build_bytes)),
            math.log1p(max(0.0, tot_probe_bytes)),
            math.log1p(max(0.0, tot_d2h_bytes)),
            math.log1p(max(0.0, tot_nl_pairs)),
            math.log1p(max(0.0, max_loops_f)),
            math.log1p(max(0.0, white_ms)),
            math.log1p(max(0.0, avg_width)),
            mean_q,
            exp_switches / n_ops_eff,
            mean_f,
            vram_ratio,
            w_ratio,
            1.0,
        ]
        with torch.no_grad():
            raw_t = torch.tensor(raw_list, dtype=cost_model.feat_mean.dtype, device=cost_model.feat_mean.device)
            if hasattr(cost_model, "feat_std") and hasattr(cost_model, "feat_mean"):
                aligned_t = torch.where(cost_model.feat_std < 1e-3, cost_model.feat_mean, raw_t)
            else:
                aligned_t = raw_t
            w_t = torch.tensor(white_ms, dtype=raw_t.dtype, device=raw_t.device)
            total_ms = float(cost_model.forward(w_t, aligned_t).item())
    else:
        total_ms = white_ms
    residual_delta = (total_ms / white_ms) - 1.0

    mem_check = cost_model.verify_discrete_memory(
        timeline_mibs=vram_timeline,
        gpu_join_build_bytes=hard_build_bytes,
        pinned_threshold_mib=pin_mib,
        single_gpu_multipass=single_gpu_multipass,
    )
    return {
        "total_ms": total_ms,
        "white_ms": white_ms,
        "residual_delta": residual_delta,
        "op_ms": total_op_ms,
        "xfer_ms": total_xfer_ms,
        "multipass_ms": total_multipass_ms,
        "mem_barrier_ms": mem_pen,
        "peak_vram_mib": peak_vram,
        "root_pred_rows": r_root,
        "discrete_memory_check": mem_check,
        "safe": bool(dplan.legal and mem_check["safe"]),
    }


def decompose_plan_gradients(
    graph: QueryGraph,
    state: ContinuousPlanState,
    estimator: DiffCardinalityEstimator,
    cost_model: Any,
    *,
    temperature: float = 1.0,
    pinned_threshold_mib: float = 0.0,
) -> dict[str, Any]:
    """精确分解总代价梯度 = 直接代价梯度(固定基数) + 经基数估计器反传的间接梯度（§11.3 阶段 8 第 5 项）。"""
    estimator.eval()
    cost_model.eval()
    for p in estimator.parameters():
        p.requires_grad_(False)
    for p in cost_model.parameters():
        p.requires_grad_(False)

    param_names = [name for name, _ in state.named_parameters()]

    def _run(detach_card: bool) -> tuple[float, float, dict[str, torch.Tensor]]:
        state.zero_grad(set_to_none=True)
        res = evaluate_continuous_plan(
            graph, state, estimator, cost_model,
            temperature=temperature,
            pinned_threshold_mib=pinned_threshold_mib,
            detach_cardinality=detach_card,
            hard=False,
        )
        res["total_ms"].backward()
        grads: dict[str, torch.Tensor] = {}
        for name, p in state.named_parameters():
            grads[name] = torch.zeros_like(p) if p.grad is None else p.grad.detach().clone()
        return float(res["total_ms"].detach().item()), float(res["root_pred_rows"].detach().item()), grads

    total_ms, root_rows, g_total = _run(detach_card=False)
    _ms2, _r2, g_direct = _run(detach_card=True)

    # 同时独立检查根基数对 edge_logits 的梯度 ∂log(1+ĉ)/∂s_e
    state.zero_grad(set_to_none=True)
    res_c = evaluate_continuous_plan(
        graph, state, estimator, cost_model,
        temperature=temperature, pinned_threshold_mib=pinned_threshold_mib,
        detach_cardinality=False, hard=False,
    )
    if res_c["root_pred_rows"].requires_grad:
        torch.log1p(res_c["root_pred_rows"]).backward()
    card_edge_grad = (
        torch.zeros_like(state.edge_logits)
        if state.edge_logits.grad is None
        else state.edge_logits.grad.detach().clone()
    )

    breakdown: dict[str, dict[str, Any]] = {}
    all_finite = True
    for name in param_names:
        gt = g_total[name]
        gd = g_direct[name]
        ge = gt - gd
        fin = bool(torch.isfinite(gt).all() and torch.isfinite(gd).all() and torch.isfinite(ge).all())
        all_finite = all_finite and fin
        breakdown[name] = {
            "total_l2": float(gt.norm().item()),
            "direct_l2": float(gd.norm().item()),
            "via_estimator_l2": float(ge.norm().item()),
            "finite": fin,
        }

    return {
        "total_ms": total_ms,
        "root_pred_rows": root_rows,
        "all_finite": all_finite,
        "card_wrt_edge_l2": float(card_edge_grad.norm().item()),
        "edge_via_estimator_l2": breakdown["edge_logits"]["via_estimator_l2"],
        "edge_direct_l2": breakdown["edge_logits"]["direct_l2"],
        "breakdown": breakdown,
    }

