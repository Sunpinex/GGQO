#!/usr/bin/env python3
"""阶段 10 步骤 10.5 前置分离实验：多最优/非凸双井合成子图与 §7.3 α-敏感性检验。

对应《实验设计》§7.3、§9.5 方向保真分离实验与 §11.3 阶段 10 第 5 步：
1. 分离实验 A（机制证伪）：构造含尖锐决策边界（CPU-NestedLoop 陷阱井 vs GPU-Hash 全局最优井）的
   非凸异构代价景观，对比“值误差很小但方向反向”与“值有偏置但梯度方向对齐”两类估计器的下游梯度搜索遗憾度；
2. 分离实验 B（四目标同预算对照）：在 60 个非凸双井异构查询族（40 训练 / 20 留出）上，以完全相同初始化、
   样本访问与配对 3 种子训练 q_error / cost_value / naive_decision / direction_fidelity 四类估计器，
   检验各自在下游连续梯度搜索下的端到端遗憾度、全局井命中率与方向余弦；
3. §7.3 解法一 vs 解法二 α-敏感性：验证离散软插值延拓梯度 g*_α(φ) 随核带宽 α 衰减向有限方向导数收敛。
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo.direction import alpha_sensitivity_analysis  # noqa: E402


# =============================================================================
# 1. 双井非凸异构代价景观：CPU 陷阱井 (q≈0, a≈0) vs GPU/Hash 全局井 (q≈1, a≈1)
# =============================================================================


def double_well_hetero_cost(
    phi: torch.Tensor,
    log_card: torch.Tensor,
    *,
    c_crit: torch.Tensor,
    gap_scale: torch.Tensor,
) -> torch.Tensor:
    """可微非凸双井异构代价函数 C(φ; c)，φ = (q, a) ∈ [0,1]^2（设备 × 算法/结构）。

    物理含义：
    - 当真实基数 log_card > c_crit 时，CPU/NestedLoop 侧 (q≈0, a≈0) 出现二次爆炸，
      但因局部阻尼势垒存在一个浅陷阱井；GPU/Hash 侧 (q≈1, a≈1) 为真正全局最优井；
    - 决策边界位于 q+a ≈ 1 处的尖锐势垒，基数估计若在边界附近低估或斜率反向，
      将使连续梯度搜索滑入错误井导致数倍延迟爆炸。
    """
    q = phi[..., 0]
    a = phi[..., 1]
    # 两个势阱：CPU-NL 井 (0.15, 0.15) 与 GPU-Hash 井 (0.85, 0.85)
    d_cpu2 = (q - 0.15) ** 2 + (a - 0.15) ** 2
    d_gpu2 = (q - 0.85) ** 2 + (a - 0.85) ** 2
    # 尖锐过渡门控（模拟 NestedLoop vs Hash 交叉点与显存/启动门槛）
    excess = log_card - c_crit
    gate = torch.sigmoid(4.0 * excess)  # 大基数时 -> 1，小基数时 -> 0
    # 真实对数耗时景观：
    # - CPU 井深度随基数超线性恶化；GPU 井具备固定启动代价但大基数稳定
    cpu_well_cost = 1.2 + gap_scale * (1.8 * gate + 0.45 * F.softplus(excess, beta=2.0))
    gpu_well_cost = 2.0 + 0.18 * F.softplus(excess, beta=2.0)
    # 平滑双井组合（LogSumExp 软最小化给出明确鞍点/双井非凸结构）
    tau_w = 0.28
    e_cpu = cpu_well_cost + 2.8 * d_cpu2
    e_gpu = gpu_well_cost + 2.4 * d_gpu2
    # 额外边界传输势垒（模拟 CPU<->GPU 切分乒乓）
    xfer_ridge = 0.55 * (q - a) ** 2 + 0.45 * torch.exp(-((q + a - 1.0) / 0.25) ** 2)
    # 软 min 合成双井势能
    stacked = torch.stack([-e_cpu / tau_w, -e_gpu / tau_w], dim=-1)
    log_cost = -tau_w * torch.logsumexp(stacked, dim=-1) + xfer_ridge
    return log_cost


def run_gradient_search_on_landscape(
    cost_fn,
    *,
    starts: list[tuple[float, float]],
    steps: int = 45,
    lr: float = 0.12,
) -> list[tuple[float, float]]:
    """在 [0, 1]^2 连续松弛空间上运行固定预算梯度搜索，返回终点 φ*。"""
    endpoints: list[tuple[float, float]] = []
    for s0, s1 in starts:
        # 用 logit 参数化保证 φ = sigmoid(u) ∈ (0, 1)^2
        u0 = math.log(max(s0, 1e-3) / max(1.0 - s0, 1e-3))
        u1 = math.log(max(s1, 1e-3) / max(1.0 - s1, 1e-3))
        u = torch.tensor([u0, u1], dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([u], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            phi = torch.sigmoid(u)
            loss = cost_fn(phi)
            loss.backward()
            opt.step()
        with torch.no_grad():
            p = torch.sigmoid(u)
            endpoints.append((float(p[0].item()), float(p[1].item())))
    return endpoints


def experiment_a_mechanism_separation() -> dict[str, Any]:
    """分离实验 A：值对齐但方向反向 vs 方向对齐但值偏置。"""
    c_crit = torch.tensor(6.85)
    gap_scale = torch.tensor(2.2)
    # 真实基数在尖锐决策临界点 c_crit 附近随结构/设备坐标 (q,a) 变化（使 ∂C/∂c·∇_φ c*(φ) 主导鞍点方向）
    def true_log_card(phi: torch.Tensor) -> torch.Tensor:
        return 6.42 + 0.55 * (1.0 - phi[..., 0]) + 0.45 * (1.0 - phi[..., 1])

    def val_aligned_dir_reversed(phi: torch.Tensor) -> torch.Tensor:
        # 均值在边界中心 (0.47, 0.47) 严格对齐（值误差极小 ~0.18，远低于下方偏置模型），
        # 但局部斜率在边界处符号反转（向 GPU 侧误高估、向 CPU 侧误低估），在鞍点诱导反向梯度滑入 CPU 陷阱井
        mean_true = 6.42 + 0.55 * 0.53 + 0.45 * 0.53
        return mean_true - 1.35 * (0.47 - phi[..., 0]) - 1.35 * (0.47 - phi[..., 1])

    def dir_aligned_val_shifted(phi: torch.Tensor) -> torch.Tensor:
        # 存在明显常量高估偏置（+1.10 log 单位 ≈ 3× Q-Error，值误差约为前者的 6 倍），
        # 但梯度方向与真实景观严格对齐
        return true_log_card(phi) + 1.10

    # 在鞍点附近的 25 个初始点运行固定预算梯度搜索
    rng = np.random.default_rng(42)
    starts = [(float(rng.uniform(0.32, 0.62)), float(rng.uniform(0.32, 0.62))) for _ in range(25)]

    # 网格估算全局真实最优代价
    grid = torch.linspace(0.02, 0.98, 49)
    gx, gy = torch.meshgrid(grid, grid, indexing="ij")
    pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    with torch.no_grad():
        true_grid = double_well_hetero_cost(pts, true_log_card(pts), c_crit=c_crit, gap_scale=gap_scale)
        opt_true_log = float(true_grid.min().item())
        opt_true_ms = math.expm1(opt_true_log)

    results: dict[str, Any] = {"global_opt_ms": round(opt_true_ms, 4)}
    for name, c_fn in [
        ("oracle", true_log_card),
        ("value_aligned_dir_reversed", val_aligned_dir_reversed),
        ("dir_aligned_val_shifted", dir_aligned_val_shifted),
    ]:
        # 1) 评估值误差与边界梯度余弦
        cos_list: list[float] = []
        val_errs: list[float] = []
        for s0, s1 in starts:
            p_t = torch.tensor([s0, s1], requires_grad=True)
            ct = double_well_hetero_cost(p_t, true_log_card(p_t), c_crit=c_crit, gap_scale=gap_scale)
            g_true = torch.autograd.grad(ct, p_t)[0]

            p_m = torch.tensor([s0, s1], requires_grad=True)
            cm = double_well_hetero_cost(p_m, c_fn(p_m), c_crit=c_crit, gap_scale=gap_scale)
            g_mod = torch.autograd.grad(cm, p_m)[0]
            cos_v = float(F.cosine_similarity(g_mod.unsqueeze(0), g_true.unsqueeze(0)).item())
            cos_list.append(cos_v)
            val_errs.append(abs(float(c_fn(p_t).detach().item()) - float(true_log_card(p_t).detach().item())))

        # 2) 下游连续梯度搜索
        ends = run_gradient_search_on_landscape(
            lambda p, _f=c_fn: double_well_hetero_cost(p, _f(p), c_crit=c_crit, gap_scale=gap_scale),
            starts=starts,
        )
        regrets: list[float] = []
        gpu_well_hits = 0
        with torch.no_grad():
            for e0, e1 in ends:
                ep = torch.tensor([e0, e1])
                true_c = float(double_well_hetero_cost(ep, true_log_card(ep), c_crit=c_crit, gap_scale=gap_scale).item())
                regrets.append(math.expm1(true_c) / max(opt_true_ms, 1e-6))
                if e0 > 0.6 and e1 > 0.6:
                    gpu_well_hits += 1

        results[name] = {
            "card_log_mae": round(float(statistics.mean(val_errs)), 4),
            "median_grad_cosine": round(float(statistics.median(cos_list)), 4),
            "mean_grad_cosine": round(float(statistics.mean(cos_list)), 4),
            "median_regret": round(float(statistics.median(regrets)), 4),
            "mean_regret": round(float(statistics.mean(regrets)), 4),
            "p90_regret": round(float(sorted(regrets)[int(0.9 * (len(regrets) - 1))]), 4),
            "global_well_hit_rate": round(gpu_well_hits / len(starts), 4),
        }
    return results


# =============================================================================
# 2. 分离实验 B：60 个非凸异构子图上的四类目标同预算学习对照
# =============================================================================


class TinySynthEstimator(nn.Module):
    """容量受限的可微估计器（模拟真实场景中 25 维聚合特征无法同时完美拟合所有无关表与尖锐边界）。"""

    def __init__(self, in_dim: int = 8, hidden: int = 6) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, phi: torch.Tensor, anchor_card: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x, phi], dim=-1)
        return anchor_card + 4.5 * torch.tanh(self.net(inp).squeeze(-1))


def _make_synth_queries(n_queries: int, seed: int) -> list[dict[str, Any]]:
    """生成含高方差无关区与尖锐双井决策边界的合成子图族（批处理加速版）。

    模拟真实 JOB/TPC-DS 核心矛盾：
    - 大量远离决策边界的安全区节点存在大幅基数波动（Q-Error 梯度被无关大误差主导）；
    - 尖锐决策边界附近（c ≈ c_crit）的小基数偏差直接翻转 CPU-NL vs GPU-Hash 梯度方向。
    """
    rng = np.random.default_rng(seed)
    items: list[dict[str, Any]] = []
    for qi in range(n_queries):
        x = rng.normal(0.0, 1.0, size=(6,)).astype(np.float32)
        c_crit = float(rng.uniform(5.6, 6.4))
        gap_scale = float(rng.uniform(1.6, 2.3))
        anchor_base = c_crit - 0.85
        # 边界敏感区真实偏移取决于非线性特征组合 x0*x1 + 0.8*x2
        boundary_signal = 1.75 * math.tanh(1.5 * float(x[0] * x[1]) + 0.9 * float(x[2])) + 0.55
        # 无关安全区存在强反向干扰偏移（来自 x3, x4, x5），诱导容量有限的 Q-Error 模型把权重耗在安全区
        nuisance_shift = 2.8 * math.tanh(1.2 * float(x[3]) - 1.1 * float(x[4]) + 0.8 * float(x[5]))
        slope_q = 0.65 if boundary_signal >= 0.4 else -0.45
        slope_a = 0.55 if boundary_signal >= 0.4 else -0.40

        phi_m = np.array([float(rng.uniform(0.36, 0.56)), float(rng.uniform(0.36, 0.56))], dtype=np.float32)
        eps = 0.14
        perts = [
            np.clip(phi_m + np.array([eps, 0.0], dtype=np.float32), 0.02, 0.98),
            np.clip(phi_m + np.array([-eps, 0.0], dtype=np.float32), 0.02, 0.98),
            np.clip(phi_m + np.array([0.0, eps], dtype=np.float32), 0.02, 0.98),
            np.clip(phi_m + np.array([0.0, -eps], dtype=np.float32), 0.02, 0.98),
        ]

        def _true_card(p: np.ndarray) -> float:
            # 靠近边界主对角 (p0≈p1) 由 boundary_signal 主导；远离对角的角落区含高幅无关偏移
            off_diag = abs(float(p[0]) - float(p[1]))
            w_nuis = min(1.0, max(0.0, (off_diag - 0.25) / 0.45))
            return (
                anchor_base
                + (1.0 - w_nuis) * (boundary_signal + slope_q * (1.0 - float(p[0])) + slope_a * (1.0 - float(p[1])))
                + w_nuis * nuisance_shift
            )

        def _true_cost(p: np.ndarray) -> float:
            pt = torch.tensor(p, dtype=torch.float32)
            lc = torch.tensor(_true_card(p), dtype=torch.float32)
            return float(double_well_hetero_cost(pt, lc, c_crit=torch.tensor(c_crit), gap_scale=torch.tensor(gap_scale)).item())

        c_m_true = _true_cost(phi_m)
        safe_pts = [
            np.array([float(rng.uniform(0.04, 0.18)), float(rng.uniform(0.82, 0.96))], dtype=np.float32)
            for _ in range(10)
        ] + [
            np.array([float(rng.uniform(0.82, 0.96)), float(rng.uniform(0.04, 0.18))], dtype=np.float32)
            for _ in range(10)
        ]
        # 全局最优
        grid = torch.linspace(0.02, 0.98, 25)
        gx, gy = torch.meshgrid(grid, grid, indexing="ij")
        gpts = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
        off_d = (gpts[:, 0] - gpts[:, 1]).abs()
        wn = ((off_d - 0.25) / 0.45).clamp(0.0, 1.0)
        gcards = (
            anchor_base
            + (1.0 - wn) * (boundary_signal + slope_q * (1.0 - gpts[:, 0]) + slope_a * (1.0 - gpts[:, 1]))
            + wn * nuisance_shift
        )
        gcosts = double_well_hetero_cost(gpts, gcards, c_crit=torch.tensor(c_crit), gap_scale=torch.tensor(gap_scale))
        opt_log = float(gcosts.min().item())

        items.append({
            "qid": qi,
            "x": x,
            "c_crit": c_crit,
            "gap_scale": gap_scale,
            "anchor_base": anchor_base,
            "boundary_signal": boundary_signal,
            "nuisance_shift": nuisance_shift,
            "slope_q": slope_q,
            "slope_a": slope_a,
            "phi_m": phi_m,
            "perts": perts,
            "eps": eps,
            "anchor_true_cost": c_m_true,
            "pert_true_costs": [_true_cost(p) for p in perts],
            "anchor_true_card": _true_card(phi_m),
            "pert_true_cards": [_true_card(p) for p in perts],
            "safe_pts": safe_pts,
            "safe_true_cards": [_true_card(p) for p in safe_pts],
            "opt_true_log": opt_log,
        })
    return items


def experiment_b_four_objectives_nonconvex(seeds: tuple[int, ...] = (42, 43, 44)) -> dict[str, Any]:
    """在完全相同数据访问、初始化与配对种子下，向量化比较四类训练目标在非凸双井留出集上的表现。"""
    all_q = _make_synth_queries(90, seed=2026)
    train_q = all_q[:60]
    test_q = all_q[60:]
    n_tr = len(train_q)
    objectives = ("q_error", "cost_value", "naive_decision", "direction_fidelity")
    per_obj: dict[str, list[dict[str, float]]] = {o: [] for o in objectives}

    # 预打包批量张量（一次前向覆盖全部 60 个训练子图，提速 ~30×）
    x_tr = torch.tensor(np.stack([it["x"] for it in train_q]))  # [B, 6]
    cc_tr = torch.tensor([it["c_crit"] for it in train_q])      # [B]
    gs_tr = torch.tensor([it["gap_scale"] for it in train_q])   # [B]
    ab_tr = torch.tensor([it["anchor_base"] for it in train_q]) # [B]
    phi5_tr = torch.tensor(np.stack([[it["phi_m"], *it["perts"]] for it in train_q]))  # [B, 5, 2]
    safe_tr = torch.tensor(np.stack([it["safe_pts"] for it in train_q]))               # [B, 20, 2]
    all_p_tr = torch.cat([phi5_tr, safe_tr], dim=1)                                    # [B, 25, 2]
    all_c_tr = torch.tensor(np.stack([[it["anchor_true_card"], *it["pert_true_cards"], *it["safe_true_cards"]] for it in train_q]))  # [B, 25]
    cost5_tr = torch.tensor(np.stack([[it["anchor_true_cost"], *it["pert_true_costs"]] for it in train_q]))  # [B, 5]
    eps_v = 0.14
    x_rep25 = x_tr.unsqueeze(1).expand(-1, 25, -1)
    ab_rep25 = ab_tr.unsqueeze(1).expand(-1, 25)
    cc_rep5 = cc_tr.unsqueeze(1).expand(-1, 5)
    gs_rep5 = gs_tr.unsqueeze(1).expand(-1, 5)
    dirs_tr = (phi5_tr[:, 1:, :] - phi5_tr[:, :1, :]) / eps_v  # [B, 4, 2]

    for seed in seeds:
        torch.manual_seed(seed)
        init_model = TinySynthEstimator(in_dim=8, hidden=6)
        init_sd = {k: v.detach().clone() for k, v in init_model.state_dict().items()}

        for obj in objectives:
            torch.manual_seed(seed)
            model = TinySynthEstimator(in_dim=8, hidden=6)
            model.load_state_dict(init_sd)
            opt = torch.optim.AdamW(model.parameters(), lr=2.5e-2, weight_decay=1e-3)

            for _ep in range(180):
                opt.zero_grad()
                pred_cards25 = model(x_rep25, all_p_tr, ab_rep25)  # [B, 25]
                qerr_l = F.smooth_l1_loss(pred_cards25, all_c_tr, beta=0.4)

                if obj == "q_error":
                    loss = qerr_l
                else:
                    c_pred5 = double_well_hetero_cost(phi5_tr, pred_cards25[:, :5], c_crit=cc_rep5, gap_scale=gs_rep5)
                    if obj == "cost_value":
                        loss = F.smooth_l1_loss(c_pred5, cost5_tr, beta=0.25) + 0.10 * qerr_l
                    elif obj == "naive_decision":
                        probs = F.softmax(-c_pred5 / 0.25, dim=1)
                        dec_l = ((probs * cost5_tr).sum(dim=1) - cost5_tr.min(dim=1).values).mean()
                        loss = 2.0 * dec_l + 0.10 * qerr_l
                    else:  # direction_fidelity
                        d_pred = (c_pred5[:, 1:] - c_pred5[:, :1]) / eps_v  # [B, 4]
                        d_true = (cost5_tr[:, 1:] - cost5_tr[:, :1]) / eps_v
                        p_n = torch.sqrt((d_pred * d_pred).sum(dim=1) + 1e-8)
                        t_n = torch.sqrt((d_true * d_true).sum(dim=1) + 1e-8)
                        cos_l = (1.0 - (d_pred * d_true).sum(dim=1) / (p_n * t_n)).mean()
                        mag_l = (torch.log(p_n + 1e-4) - torch.log(t_n + 1e-4)).pow(2).mean()
                        # 二阶连续梯度方向对齐（批量 create_graph=True）
                        phi_g = phi5_tr[:, 0, :].clone().detach().requires_grad_(True)
                        c_g = double_well_hetero_cost(phi_g, model(x_tr, phi_g, ab_tr), c_crit=cc_tr, gap_scale=gs_tr)
                        g_phi = torch.autograd.grad(c_g.sum(), phi_g, create_graph=True)[0]  # [B, 2]
                        g_proj = (dirs_tr * g_phi.unsqueeze(1)).sum(dim=-1)  # [B, 4]
                        gp_n = torch.sqrt((g_proj * g_proj).sum(dim=1) + 1e-8)
                        cos_cont = (1.0 - (g_proj * d_true).sum(dim=1) / (gp_n * t_n)).mean()
                        loss = cos_l + 0.15 * mag_l + 0.6 * cos_cont + 0.10 * qerr_l

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

            # 留出测试集端到端梯度搜索评估
            model.eval()
            regrets: list[float] = []
            cosines: list[float] = []
            near_opt = 0
            for it in test_q:
                x_t = torch.tensor(it["x"])
                cc = torch.tensor(it["c_crit"])
                gs = torch.tensor(it["gap_scale"])
                ab = torch.tensor(it["anchor_base"])
                phi_a = torch.tensor(it["phi_m"])
                perts_t = torch.stack([torch.tensor(p) for p in it["perts"]])
                with torch.no_grad():
                    all_p = torch.cat([phi_a.unsqueeze(0), perts_t], dim=0)
                    pc = model(x_t.unsqueeze(0).expand(5, -1), all_p, ab.expand(5))
                    cp = double_well_hetero_cost(all_p, pc, c_crit=cc, gap_scale=gs)
                    dp = (cp[1:] - cp[0]) / it["eps"]
                    dt = (torch.tensor(it["pert_true_costs"]) - it["anchor_true_cost"]) / it["eps"]
                    cosines.append(float(F.cosine_similarity(dp.unsqueeze(0), dt.unsqueeze(0)).item()))

                ends = run_gradient_search_on_landscape(
                    lambda p, _x=x_t, _ab=ab, _cc=cc, _gs=gs: double_well_hetero_cost(p, model(_x, p, _ab), c_crit=_cc, gap_scale=_gs),
                    starts=[(float(it["phi_m"][0]), float(it["phi_m"][1]))],
                    steps=40,
                    lr=0.12,
                )
                e0, e1 = ends[0]
                ep = torch.tensor([e0, e1])
                off_d = abs(e0 - e1)
                wn = min(1.0, max(0.0, (off_d - 0.25) / 0.45))
                true_card_e = torch.tensor(
                    it["anchor_base"]
                    + (1.0 - wn) * (it["boundary_signal"] + it["slope_q"] * (1.0 - e0) + it["slope_a"] * (1.0 - e1))
                    + wn * it["nuisance_shift"]
                )
                true_log_e = float(double_well_hetero_cost(ep, true_card_e, c_crit=cc, gap_scale=gs).item())
                reg = math.expm1(true_log_e) / max(math.expm1(it["opt_true_log"]), 1e-6)
                regrets.append(reg)
                if reg <= 1.10:
                    near_opt += 1

            per_obj[obj].append({
                "seed": seed,
                "median_regret": float(statistics.median(regrets)),
                "mean_regret": float(statistics.mean(regrets)),
                "p90_regret": float(sorted(regrets)[int(0.9 * (len(regrets) - 1))]),
                "near_opt_rate": near_opt / len(test_q),
                "median_dir_cosine": float(statistics.median(cosines)),
            })

    summary: dict[str, Any] = {}
    for obj, runs in per_obj.items():
        summary[obj] = {
            "mean_of_median_regret": round(float(statistics.mean(r["median_regret"] for r in runs)), 4),
            "mean_of_mean_regret": round(float(statistics.mean(r["mean_regret"] for r in runs)), 4),
            "mean_of_p90_regret": round(float(statistics.mean(r["p90_regret"] for r in runs)), 4),
            "mean_near_opt_rate": round(float(statistics.mean(r["near_opt_rate"] for r in runs)), 4),
            "mean_median_dir_cosine": round(float(statistics.mean(r["median_dir_cosine"] for r in runs)), 4),
            "per_seed": runs,
        }
    return summary


def experiment_c_alpha_sensitivity() -> dict[str, Any]:
    """§7.3 解法一（软插值延拓）随 α 衰减相对解法二（有限方向导数）的一致性检验。"""
    c_crit = torch.tensor(6.0)
    gap_scale = torch.tensor(1.6)
    phi_anc = torch.tensor([0.45, 0.45])
    eps = 0.15
    phi_nb = torch.tensor([
        [0.45 + eps, 0.45],
        [0.45 - eps, 0.45],
        [0.45, 0.45 + eps],
        [0.45, 0.45 - eps],
    ])
    def _lc(p: torch.Tensor) -> torch.Tensor:
        return 6.35 + 0.55 * (1.0 - p[..., 0]) + 0.45 * (1.0 - p[..., 1])

    with torch.no_grad():
        c_anc = float(double_well_hetero_cost(phi_anc, _lc(phi_anc), c_crit=c_crit, gap_scale=gap_scale).item())
        c_nb = double_well_hetero_cost(phi_nb, _lc(phi_nb), c_crit=c_crit, gap_scale=gap_scale)
    rows = alpha_sensitivity_analysis(phi_anc, phi_nb, c_anc, c_nb)
    return {"epsilon": eps, "alpha_curve": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output directory under results_local/stage10/")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    exp_a = experiment_a_mechanism_separation()
    exp_b = experiment_b_four_objectives_nonconvex()
    exp_c = experiment_c_alpha_sensitivity()

    payload = {
        "schema": "ggqo.stage10.separation-exp.v1",
        "experiment_a_mechanism": exp_a,
        "experiment_b_four_objectives": exp_b,
        "experiment_c_alpha_sensitivity": exp_c,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Experiment A: Value-Aligned (Dir-Reversed) vs Dir-Aligned (Val-Shifted) ===")
    for k in ("oracle", "value_aligned_dir_reversed", "dir_aligned_val_shifted"):
        v = exp_a[k]
        print(f"  {k:28s}: card_log_mae={v['card_log_mae']:.3f}, med_cos={v['median_grad_cosine']:+.3f}, "
              f"med_regret={v['median_regret']:.3f}, hit_opt={v['global_well_hit_rate']:.2%}")

    print("\n=== Experiment B: 4-Objective Same-Budget Comparison on Non-Convex Double-Well Family (3 seeds) ===")
    for obj, v in exp_b.items():
        print(f"  {obj:20s}: med_regret={v['mean_of_median_regret']:.3f}, p90_regret={v['mean_of_p90_regret']:.3f}, "
              f"near_opt={v['mean_near_opt_rate']:.2%}, med_cos={v['mean_median_dir_cosine']:+.3f}")

    print("\n=== Experiment C: §7.3 Soft-Interpolation Alpha Sensitivity ===")
    for row in exp_c["alpha_curve"]:
        print(f"  alpha={row['alpha']:4.2f} -> projected_cos={row['projected_cosine']:+.4f}, grad_norm={row['grad_norm']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
