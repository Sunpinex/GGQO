# -*- coding: utf-8 -*-
"""阶段 10：面向梯度方向保真的可微基数估计器训练框架（§7、§9.5、§11.3 阶段 10）。

严格冻结契约：
- 不修改阶段 6 冻结灰盒代价模型、阶段 8 表示/估计器结构与阶段 9 联合搜索器；
- 仅针对 DiffCardinalityEstimator 参数 θ 定义四类公平同预算训练目标：
    1) q_error            : 点误差目标（所有共享实测树连接节点的 SmoothL1）；
    2) cost_value         : 成本值型目标（Flow-Loss / Plan-Error 式整计划绝对耗时对齐）；
    3) naive_decision     : 朴素反传决策目标（候选集 soft-argmin 期望真实耗时遗憾度）；
    4) direction_fidelity : 方向保真目标（按变量块分组的方向导数余弦 + 尺度不变幅值校准
                            + 二阶连续梯度对齐 + UCB 不可判定值回退）。
- 强制隔离测试集与验证集（禁止 val / test 进入任何标签采集或训练输入）。
"""
from __future__ import annotations

import math
import statistics
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .estimator import DiffCardinalityEstimator, evaluate_continuous_plan
from .representation import (
    ContinuousPlanState,
    DecodeLimits,
    DiscretePlan,
    JoinTreeNode,
    QueryGraph,
    discrete_plan_to_solution,
    legal_perturbations,
    validate_discrete_plan,
)

PERTURBATION_BLOCKS: tuple[str, ...] = ("device", "algo_dir", "structure", "residency")
TRAINING_OBJECTIVES: tuple[str, ...] = (
    "q_error",
    "cost_value",
    "naive_decision",
    "direction_fidelity",
)


# =============================================================================
# 1. 严格数据隔离守卫与离散计划无损序列化
# =============================================================================


def assert_no_test_split(splits: list[str] | set[str], *, context: str = "") -> None:
    if any(str(s).lower() == "test" for s in splits):
        raise RuntimeError(f"阶段 10 禁止接触正式盲测集 test！context={context}")


def assert_train_splits_only(splits: list[str] | set[str], *, context: str = "") -> None:
    assert_no_test_split(splits, context=context)
    if any(str(s).lower() == "val" for s in splits):
        raise RuntimeError(f"阶段 10 训练与方向标签采集禁止接触独立验证集 val！context={context}")


def serialize_join_tree(node: JoinTreeNode) -> dict[str, Any]:
    return {
        "aliases": list(node.aliases),
        "device": node.device,
        "rel_idx": node.rel_idx,
        "residency": node.residency,
        "algorithm": node.algorithm,
        "predicates": list(node.predicates),
        "join_type": node.join_type,
        "fused_with_outer": bool(node.fused_with_outer),
        "join_idx": node.join_idx,
        "direction_swapped": bool(node.direction_swapped),
        "outer": None if node.outer is None else serialize_join_tree(node.outer),
        "inner": None if node.inner is None else serialize_join_tree(node.inner),
    }


def deserialize_join_tree(graph: QueryGraph, payload: dict[str, Any]) -> JoinTreeNode:
    aliases = tuple(str(a) for a in payload["aliases"])
    rel_idx = payload.get("rel_idx")
    if rel_idx is None and len(aliases) == 1:
        rel_idx = graph.alias_index(aliases[0])
    outer = None if payload.get("outer") is None else deserialize_join_tree(graph, payload["outer"])
    inner = None if payload.get("inner") is None else deserialize_join_tree(graph, payload["inner"])
    return JoinTreeNode(
        aliases=aliases,
        device=str(payload["device"]),
        rel_idx=None if rel_idx is None else int(rel_idx),
        residency=str(payload.get("residency", "host")),
        outer=outer,
        inner=inner,
        algorithm=payload.get("algorithm"),
        predicates=tuple(str(p) for p in payload.get("predicates", ())),
        join_type=str(payload.get("join_type", "inner")),
        fused_with_outer=bool(payload.get("fused_with_outer", False)),
        join_idx=None if payload.get("join_idx") is None else int(payload["join_idx"]),
        direction_swapped=bool(payload.get("direction_swapped", False)),
    )


def serialize_discrete_plan(dplan: DiscretePlan) -> dict[str, Any]:
    return {
        "root": serialize_join_tree(dplan.root),
        "preagg_device": dplan.preagg_device,
        "workers": int(dplan.workers),
        "residency": dict(dplan.residency),
        "pinned_threshold_mib": float(dplan.pinned_threshold_mib),
        "tree_edges": [list(e) for e in dplan.tree_edges],
    }


def deserialize_discrete_plan(graph: QueryGraph, payload: dict[str, Any]) -> DiscretePlan:
    root = deserialize_join_tree(graph, payload["root"])
    dplan = DiscretePlan(
        root=root,
        preagg_device=payload.get("preagg_device"),
        workers=int(payload.get("workers", 0)),
        residency=dict(payload.get("residency", {})),
        pinned_threshold_mib=float(payload.get("pinned_threshold_mib", 0.0)),
        tree_edges=[tuple(e) for e in payload.get("tree_edges", [])],
    )
    dplan.problems = validate_discrete_plan(graph, dplan, check_device_map=False)
    dplan.legal = len(dplan.problems) == 0
    return dplan


# =============================================================================
# 2. 按变量块分组的合法单步扰动与步长定义（§7.2、§11.3 第 3 步）
# =============================================================================


def classify_perturbation_block(name: str, raw_block: str = "") -> str | None:
    """将 legal_perturbations 输出映射到阶段 10 异质变量块。"""
    if name.startswith(("scan:", "join:", "preagg->", "gpu_spine:")):
        return "device"
    if name.startswith(("algo:", "swap:", "idx_nl:", "swap_gpu:")):
        return "algo_dir"
    if name.startswith(("tree_edge:", "rotate:")):
        return "structure"
    if name.startswith("cache:") or raw_block == "residency_flip":
        return "residency"
    # parallel_flip 沿用阶段 7 冻结外部规则，不纳入阶段 10 基数方向训练块
    return None


def _plan_block_coords(graph: QueryGraph, dplan: DiscretePlan, block: str) -> np.ndarray:
    """提取离散计划在指定变量块内的规范化实值坐标向量（用于步长 ε 与解法一插值）。"""
    sol = discrete_plan_to_solution(graph, dplan)
    if block == "device":
        scan_q = (sol.device > 0).astype(np.float64)
        join_q = (sol.join_device > 0).astype(np.float64) if sol.join_device is not None else np.zeros((0,), dtype=np.float64)
        pre_q = np.array([1.0 if dplan.preagg_device == "gpu" else 0.0], dtype=np.float64) if graph.has_aggregation else np.zeros((0,), dtype=np.float64)
        return np.concatenate([scan_q, join_q, pre_q])
    if block == "algo_dir":
        jdir = (sol.join_direction > 0).astype(np.float64) if sol.join_direction is not None else np.zeros((0,), dtype=np.float64)
        if sol.join_algo_cpu is not None and sol.join_algo_cpu.size > 0:
            ac = np.zeros_like(sol.join_algo_cpu, dtype=np.float64)
            ac[np.arange(len(ac)), np.argmax(sol.join_algo_cpu, axis=1)] = 1.0
            ac_flat = ac.reshape(-1)
        else:
            ac_flat = np.zeros((0,), dtype=np.float64)
        # idx_nl / swap_gpu 同时翻转设备位，把节点设备坐标附在末尾以防步长为 0
        jdev = (sol.join_device > 0).astype(np.float64) if sol.join_device is not None else np.zeros((0,), dtype=np.float64)
        return np.concatenate([jdir, ac_flat, jdev])
    if block == "structure":
        # 用规范化内部子集指示 + 边权重排序表达树结构距离
        edges = sorted(graph.predicates.keys())
        e_vec = np.array([float(sol.adjacency[u, v]) for u, v in edges], dtype=np.float64)
        if e_vec.size > 0 and np.max(np.abs(e_vec)) > 0:
            e_vec = e_vec / max(1.0, float(np.max(np.abs(e_vec))))
        return e_vec
    if block == "residency":
        return (sol.residency > 0).astype(np.float64)
    raise ValueError(f"Unknown perturbation block: {block}")


def perturbation_step_size(
    graph: QueryGraph,
    anchor: DiscretePlan,
    pert: DiscretePlan,
    block: str,
) -> tuple[float, np.ndarray]:
    """计算合法扰动在对应变量块内的欧氏步长 ε_i 与方向向量 Δ_i。"""
    c0 = _plan_block_coords(graph, anchor, block)
    c1 = _plan_block_coords(graph, pert, block)
    if block == "structure":
        # 结合边权向量差与树内部子集对称差，确保任意拓扑旋转步长严格大于 0
        s0 = {tuple(sorted(nd.aliases)) for nd in anchor.root.iter_postorder() if not nd.is_leaf}
        s1 = {tuple(sorted(nd.aliases)) for nd in pert.root.iter_postorder() if not nd.is_leaf}
        sym_diff = len(s0.symmetric_difference(s1))
        delta = c1 - c0
        eps = float(math.sqrt(max(1.0, float(sym_diff) + float(np.dot(delta, delta)))))
        return eps, delta
    delta = c1 - c0
    eps = float(np.linalg.norm(delta))
    if eps < 1e-6:
        eps = 1.0
    return eps, delta


def generate_grouped_perturbations(
    graph: QueryGraph,
    anchor: DiscretePlan,
    *,
    limits: DecodeLimits | None = DecodeLimits(),
    respect_cache_mask: bool = True,
    require_device_map: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """生成锚点计划按变量块分组的全部合法单步扰动（含步长 ε 与结构去重）。"""
    raw = legal_perturbations(
        graph,
        anchor,
        limits=limits,
        respect_cache_mask=respect_cache_mask,
    )
    grouped: dict[str, list[dict[str, Any]]] = {b: [] for b in PERTURBATION_BLOCKS}
    anchor_dmap = anchor.to_device_map() if require_device_map else None

    for nb in raw["neighbors"]:
        block = classify_perturbation_block(nb["name"], nb["block"])
        if block is None:
            continue
        cand: DiscretePlan = nb["plan"]
        if require_device_map:
            probs = validate_discrete_plan(graph, cand, limits=limits, check_device_map=True)
            if probs:
                continue
            # 跳过与锚点导出 device_map 完全无差别的等价扰动（如无操作融合位差异）
            if cand.to_device_map() == anchor_dmap:
                continue
        eps, delta = perturbation_step_size(graph, anchor, cand, block)
        grouped[block].append({
            "block": block,
            "raw_block": nb["block"],
            "name": nb["name"],
            "step_size": float(eps),
            "delta_vec": delta.tolist(),
            "plan": cand,
        })
    return grouped


# =============================================================================
# 3. 配对执行参考方向估计、UCB 不可判定门控与解法一软插值延拓（§7.2–§7.3）
# =============================================================================


def compute_paired_direction_stats(
    anchor_runs_ms: list[float],
    pert_runs_ms: list[float],
    *,
    step_size: float = 1.0,
    z_ucb: float = 1.645,
    min_log_delta: float = 0.04,
    se_floor: float = 0.012,
    timeout_ms: float | None = None,
    anchor_timed_out: bool = False,
    pert_timed_out: bool = False,
) -> dict[str, Any]:
    """根据配对交错执行的 R 次实测耗时计算稳健参考方向导数与单侧 UCB 不可判定标记。"""
    n_pairs = min(len(anchor_runs_ms), len(pert_runs_ms))
    if n_pairs <= 0:
        raise ValueError("Need at least one paired execution run")
    a_vals = [max(0.05, float(x)) for x in anchor_runs_ms[:n_pairs]]
    p_vals = [max(0.05, float(x)) for x in pert_runs_ms[:n_pairs]]

    log_diffs = [math.log1p(p) - math.log1p(a) for a, p in zip(a_vals, p_vals)]
    ms_diffs = [p - a for a, p in zip(a_vals, p_vals)]

    # 中位数抗离群（R=3 时与 median-of-means 一致）
    delta_log = float(statistics.median(log_diffs))
    delta_ms = float(statistics.median(ms_diffs))
    a_med = float(statistics.median(a_vals))
    p_med = float(statistics.median(p_vals))

    if n_pairs >= 2:
        sd_log = float(statistics.stdev(log_diffs))
        se_log = max(se_floor, sd_log / math.sqrt(n_pairs))
    else:
        sd_log = 0.0
        se_log = max(se_floor, 0.05)

    abs_d = abs(delta_log)
    ucb_lower = abs_d - z_ucb * se_log

    # 右删失超时处理：若仅一侧超时且另一侧明显更快，方向明确可判定；若双侧均超时则不可判定
    if anchor_timed_out and pert_timed_out:
        determinate = False
        indeterminate_reason = "both_timeout"
    elif (anchor_timed_out != pert_timed_out) and abs_d >= min_log_delta:
        determinate = True
        indeterminate_reason = None
    elif ucb_lower > 0.0 and abs_d >= min_log_delta:
        determinate = True
        indeterminate_reason = None
    else:
        determinate = False
        indeterminate_reason = "below_ucb_or_min_delta"

    eps = max(float(step_size), 1e-6)
    return {
        "n_pairs": n_pairs,
        "anchor_med_ms": a_med,
        "pert_med_ms": p_med,
        "delta_ms": delta_ms,
        "delta_log": delta_log,
        "dir_deriv": delta_log / eps,
        "step_size": eps,
        "sd_log": sd_log,
        "se_log": se_log,
        "ucb_lower": ucb_lower,
        "snr": abs_d / max(se_log, 1e-6),
        "determinate": bool(determinate),
        "indeterminate_reason": indeterminate_reason,
        "censored": bool(anchor_timed_out or pert_timed_out),
        "timeout_ms": timeout_ms,
    }


def soft_interpolation_reference_gradient(
    phi_anchor: torch.Tensor,
    phi_points: torch.Tensor,
    costs: torch.Tensor,
    *,
    alpha: float = 0.5,
) -> torch.Tensor:
    """§7.3 解法一：离散实测代价软插值延拓 C~*_α(φ) 的精确解析梯度 g*_α(φ) = ∇_φ C~*_α(φ)。

    参数：
        phi_anchor : [D] 锚点坐标
        phi_points : [K, D] 含锚点及邻域离散计划的坐标矩阵
        costs      : [K] 各离散计划的实测对数代价 log(1 + C*(π))
        alpha      : 核带宽参数（α -> 0 时向锚点局部有限差分收敛）
    """
    a = max(float(alpha), 1e-4)
    diff = phi_points - phi_anchor.unsqueeze(0)  # [K, D]
    dist2 = (diff * diff).sum(dim=-1)  # [K]
    weights = F.softmax(-dist2 / a, dim=0)  # [K]
    c_tilde = (weights * costs).sum()
    # ∇_φ [sum_k w_k C_k] = (2/α) * sum_k w_k * (C_k - C~) * (π_k - φ)
    grad = (2.0 / a) * ((weights * (costs - c_tilde)).unsqueeze(-1) * diff).sum(dim=0)
    return grad


def alpha_sensitivity_analysis(
    phi_anchor: torch.Tensor,
    phi_neighbors: torch.Tensor,
    anchor_cost: float,
    neighbor_costs: torch.Tensor,
    alphas: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
) -> list[dict[str, float]]:
    """检验 §7.3 解法一（软插值延拓）随 α 变化相对解法二（有限方向导数）的投影余弦一致性。"""
    pts = torch.cat([phi_anchor.unsqueeze(0), phi_neighbors], dim=0)
    c_all = torch.cat([torch.tensor([float(anchor_cost)], dtype=neighbor_costs.dtype), neighbor_costs], dim=0)
    dirs = phi_neighbors - phi_anchor.unsqueeze(0)  # [V, D]
    norms = dirs.norm(dim=-1).clamp(min=1e-6)
    unit_dirs = dirs / norms.unsqueeze(-1)
    fd_derivs = (neighbor_costs - float(anchor_cost)) / norms  # [V]

    rows: list[dict[str, float]] = []
    for a in alphas:
        g_alpha = soft_interpolation_reference_gradient(phi_anchor, pts, c_all, alpha=a)
        proj = unit_dirs @ g_alpha  # [V]
        if fd_derivs.numel() >= 2 and float(proj.norm()) > 1e-12 and float(fd_derivs.norm()) > 1e-12:
            cos_sim = float(F.cosine_similarity(proj.unsqueeze(0), fd_derivs.unsqueeze(0)).item())
        elif fd_derivs.numel() == 1 and float(proj.abs().item()) > 1e-12:
            cos_sim = 1.0 if float(proj[0] * fd_derivs[0]) > 0 else -1.0
        else:
            cos_sim = 0.0
        rows.append({
            "alpha": float(a),
            "projected_cosine": cos_sim,
            "grad_norm": float(g_alpha.norm().item()),
            "fd_norm": float(fd_derivs.norm().item()),
        })
    return rows


# =============================================================================
# 4. 可微离散计划快速求值（对估计器 θ 完全可导，与阶段 9 精确等价）
# =============================================================================


def evaluate_discrete_plan_diff(
    graph: QueryGraph,
    dplan: DiscretePlan,
    estimator: DiffCardinalityEstimator,
    cost_model: Any,
    *,
    use_residual: bool = True,
    pinned_threshold_mib: float | None = None,
) -> dict[str, torch.Tensor]:
    """对离散计划执行与 evaluate_discrete_plan 数学等价、但对 θ 全程可微的灰盒求值。

    优势：无需构造 ContinuousPlanState 或求解 Kirchhoff 矩阵，直接经由
    estimator.predict_join_node(graph, dplan.root) 将梯度 ∂T̂/∂θ 精确回传至估计器权重。
    """
    dtype = estimator.feat_mean.dtype
    device = estimator.feat_mean.device
    zero = torch.zeros((), dtype=dtype, device=device)
    one = torch.ones((), dtype=dtype, device=device)

    card_memo = estimator.predict_join_node(graph, dplan.root, edge_weights=None)
    alias_to_idx = graph._alias_to_idx

    TUPLE_HDR = 24.0
    hw = cost_model.hw
    scan_cfg = hw["scan"]
    join_cfg = hw["join"]
    ops_cfg = hw["operators"]
    pcie_cfg = hw["pcie"]
    mem_cfg = hw["memory"]
    par_cfg = hw["parallel"]

    pin_mib = float(dplan.pinned_threshold_mib if pinned_threshold_mib is None else pinned_threshold_mib)
    w_f = max(0.0, float(dplan.workers))
    inv_speedup = 1.0 / (1.0 + float(par_cfg["par_A"]) * (1.0 - math.exp(-float(par_cfg["par_b"]) * w_f)))
    gpu_scan_startup_w = float(scan_cfg["gpu_scan_startup_ms"]) + w_f * float(ops_cfg["gpu_worker_setup_ms"])
    gpu_join_startup_w = float(join_cfg["gpu_join_startup_ms"]) + w_f * float(ops_cfg["gpu_worker_setup_ms"])
    has_w_val = w_f / (w_f + 1e-4)

    cache_factor = float(scan_cfg["cache_factor"])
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
    gpu_build_rate = float(mem_cfg["managed_ms_per_b"]) if (pin_mib <= 0.0) else float(join_cfg["gpu_join_build_ms_per_b"])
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
    base_vram = torch.tensor(float(mem_cfg["base_mib"]), dtype=dtype, device=device)

    def _smax_t(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        eps = 1e-5 * (a.abs() + b.abs()) + 1e-6
        d = a - b
        return 0.5 * (a + b + torch.sqrt(d * d + eps * eps))

    def _sort_ms_t(r: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return _smax_t(r * torch.log1p(r) * sort_rlogr, b * sort_b_rate) * inv_speedup

    def _kds_d2h(r: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return b * d2h_inv_bw + (r * kds_row_ms + b * kds_byte_ms) * inv_speedup

    nodes = list(dplan.root.iter_postorder())
    node_rows: dict[int, torch.Tensor] = {}
    node_width: dict[int, torch.Tensor] = {}
    node_scan_ms: dict[int, float] = {}
    node_sub_ms: dict[int, torch.Tensor] = {}

    total_op_ms = zero
    total_xfer_ms = zero
    total_multipass_ms = zero
    tot_scan_bytes = 0.0
    tot_build_bytes = zero
    tot_probe_bytes = zero
    tot_d2h_bytes = zero
    tot_nl_pairs = zero
    max_loops_t = one
    sum_width = zero
    n_width = 0
    sum_q = 0.0
    n_q = 0
    exp_switches = 0.0
    sum_f_eff = 0.0
    n_edges_eval = 0

    cum_vram = base_vram
    timeline: list[torch.Tensor] = [base_vram]

    for nd in nodes:
        nid = id(nd)
        key = nd.aliases if len(nd.aliases) == 1 else tuple(sorted(nd.aliases))
        st = card_memo[key]
        rows = st["rows"].clamp(min=1.0)
        width = st["width"].detach().clamp(min=4.0)
        node_rows[nid] = rows
        node_width[nid] = width
        sum_width = sum_width + width
        n_width += 1

        is_gpu = (nd.device == "gpu")
        if nd.is_leaf:
            alias = nd.aliases[0]
            br = max(0.0, float(graph.base_rows.get(alias, graph.rows.get(alias, 1000.0))))
            sw = max(0.0, float(graph.scan_row_bytes.get(alias, graph.widths.get(alias, 64.0))))
            b_scan = br * (sw + TUPLE_HDR)
            tot_scan_bytes += b_scan
            c_scale = cache_factor if (nd.residency == "cached") else 1.0
            if is_gpu:
                a1, a2 = b_scan / gpu_bw, br * gpu_row_ms
                g_work = 0.5 * (a1 + a2 + math.hypot(a1 - a2, 1e-5 * (abs(a1) + abs(a2)) + 1e-6))
                t_sc = gpu_scan_startup_w + g_work * c_scale
                sum_q += 1.0
            else:
                a1, a2 = b_scan / cpu_bw, br * cpu_row_ms
                c_work = 0.5 * (a1 + a2 + math.hypot(a1 - a2, 1e-5 * (abs(a1) + abs(a2)) + 1e-6))
                t_sc = cpu_scan_startup + (c_work * c_scale) * inv_speedup
            n_q += 1
            node_scan_ms[nid] = t_sc
            t_sc_t = torch.tensor(t_sc, dtype=dtype, device=device)
            node_sub_ms[nid] = t_sc_t
            total_op_ms = total_op_ms + t_sc_t
            timeline.append(cum_vram + (64.0 if is_gpu else 0.0))
            continue

        assert nd.outer is not None and nd.inner is not None
        lo_id, ri_id = id(nd.outer), id(nd.inner)
        r_out, r_in = node_rows[lo_id], node_rows[ri_id]
        w_out, w_in = node_width[lo_id], node_width[ri_id]
        b_probe = r_out * (w_out + TUPLE_HDR)
        b_build = r_in * (w_in + TUPLE_HDR)
        b_out = rows * (width + TUPLE_HDR)

        lo_gpu = (nd.outer.device == "gpu")
        ri_gpu = (nd.inner.device == "gpu")
        lo_cached = nd.outer.is_leaf and (nd.outer.residency == "cached")
        ri_cached = nd.inner.is_leaf and (nd.inner.residency == "cached")

        tot_build_bytes = tot_build_bytes + b_build
        tot_probe_bytes = tot_probe_bytes + b_probe

        if is_gpu:
            sum_q += 1.0
            f_eff = 1.0 if (nd.fused_with_outer and lo_gpu) else 0.0
            t_join = (1.0 - f_eff) * gpu_join_startup_w + b_build * gpu_build_rate + b_probe * gpu_probe_rate + b_out * gpu_mat_rate
        else:
            algo = nd.algorithm or "hash"
            if algo == "hash":
                t_join = cpu_join_startup + (b_build * cpu_build_rate + b_probe * cpu_probe_rate + b_out * cpu_mat_rate) * inv_speedup
            elif algo == "merge":
                t_join = _sort_ms_t(r_out, b_probe) + _sort_ms_t(r_in, b_build) + (b_probe + b_build + b_out) * cpu_merge_rate * inv_speedup
            else:  # nestloop
                outer_idxs = [alias_to_idx[a] for a in nd.outer.aliases]
                fan = (
                    graph.inner_leaf_index_fanout(outer_idxs, nd.inner.rel_idx)
                    if (nd.inner.is_leaf and nd.inner.rel_idx is not None and not ri_gpu)
                    else None
                )
                if fan is not None:
                    fan_t = torch.tensor(float(fan), dtype=dtype, device=device)
                    r_match = torch.minimum(
                        torch.maximum(fan_t, (rows / r_out.clamp(min=1.0)).clamp(min=0.05)),
                        r_in.clamp(min=1.0),
                    )
                    t_join = r_out * (idx_probe_ms + r_match * idx_row_rate) * inv_speedup - node_scan_ms.get(ri_id, 0.0)
                else:
                    pairs = r_out * r_in
                    t_join = (b_build * mat_write_rate + pairs * nl_pair_rate) * inv_speedup
                    tot_nl_pairs = tot_nl_pairs + pairs
                max_loops_t = _smax_t(max_loops_t, 1.0 + r_out)
        n_q += 1
        total_op_ms = total_op_ms + t_join
        node_sub_ms[nid] = node_sub_ms[lo_id] + t_join

        # 跨设备传输（与 evaluate_continuous_plan 精确对齐）
        for child_gpu, child_cached, c_rows, c_bytes, fused_flag in (
            (lo_gpu, lo_cached, r_out, b_probe, bool(nd.fused_with_outer)),
            (ri_gpu, ri_cached, r_in, b_build, False),
        ):
            n_edges_eval += 1
            if child_gpu and is_gpu and fused_flag:
                sum_f_eff += 1.0
            if child_gpu != is_gpu:
                exp_switches += 1.0
                if is_gpu and not child_gpu:
                    if not child_cached:
                        total_xfer_ms = total_xfer_ms + (c_bytes * h2d_inv_bw + dma_startup)
                else:
                    total_xfer_ms = total_xfer_ms + (dma_startup + _kds_d2h(c_rows, c_bytes))
                    tot_d2h_bytes = tot_d2h_bytes + c_bytes

        if is_gpu:
            build_mib = (b_build * 1.8) / float(1 << 20)
            cum_vram = cum_vram + build_mib
            if pin_mib > 0.0:
                total_multipass_ms = total_multipass_ms + cost_model.pinned_multipass_ms(
                    build_mibs=build_mib.unsqueeze(0),
                    outer_ms=node_sub_ms[lo_id].unsqueeze(0),
                    q_join=one.unsqueeze(0),
                    pinned_threshold_mib=pin_mib,
                ).sum()
        timeline.append(cum_vram + (64.0 if is_gpu else 0.0))

    root_id = id(dplan.root)
    root_rows = node_rows[root_id]
    root_width = node_width[root_id]
    root_bytes = root_rows * (root_width + TUPLE_HDR)
    root_gpu = (dplan.root.device == "gpu")
    root_cached = dplan.root.is_leaf and (dplan.root.residency == "cached")

    if graph.has_aggregation:
        pre_gpu = (dplan.preagg_device == "gpu")
        out_rows = (root_rows * 0.05).clamp(min=1.0, max=1000.0)
        out_bytes = out_rows * (root_width + TUPLE_HDR)
        f_agg = 1.0 if (pre_gpu and root_gpu) else 0.0
        if pre_gpu:
            t_agg = (1.0 - f_agg) * gpu_scan_startup_w + root_rows * agg_gpu_row + out_rows * agg_gpu_grp + _kds_d2h(out_rows, out_bytes)
            sum_q += 1.0
            tot_d2h_bytes = tot_d2h_bytes + out_bytes
        else:
            t_agg = (root_rows * agg_cpu_row + out_rows * agg_cpu_grp) * inv_speedup
        total_op_ms = total_op_ms + t_agg
        n_q += 1
        n_edges_eval += 1
        sum_f_eff += f_agg
        if root_gpu != pre_gpu:
            exp_switches += 1.0
            if pre_gpu and not root_gpu:
                if not root_cached:
                    total_xfer_ms = total_xfer_ms + (root_bytes * h2d_inv_bw + dma_startup)
            else:
                total_xfer_ms = total_xfer_ms + (dma_startup + _kds_d2h(root_rows, root_bytes))
                tot_d2h_bytes = tot_d2h_bytes + root_bytes
    elif root_gpu:
        total_xfer_ms = total_xfer_ms + _kds_d2h(root_rows, root_bytes)
        tot_d2h_bytes = tot_d2h_bytes + root_bytes

    if w_f > 0.0:
        total_op_ms = total_op_ms + has_w_val * (gather_startup + w_f * gpu_worker_setup + root_bytes * gather_b_rate)

    timeline_t = torch.stack(timeline)
    peak_vram = cost_model.peak_vram_mib(timeline_t, hard=True)
    if pin_mib > 0.0:
        mem_pen = zero
    else:
        mem_pen, _ = cost_model.mem_barrier_ms(peak_vram, conformal=False)
    white_ms = (total_op_ms + total_xfer_ms + total_multipass_ms + mem_pen).clamp(min=1e-4)

    n_ops_eff = max(1, n_q)
    avg_width = sum_width / max(1, n_width)
    mean_q = torch.tensor(sum_q / n_ops_eff, dtype=dtype, device=device)
    mean_sw = torch.tensor(exp_switches / n_ops_eff, dtype=dtype, device=device)
    mean_f = torch.tensor(sum_f_eff / max(1, n_edges_eval), dtype=dtype, device=device)
    vram_ratio = peak_vram / float(mem_cfg["vram_cap_mib"])
    w_ratio = torch.tensor(w_f / max(1.0, float(par_cfg["max_workers"])), dtype=dtype, device=device)

    raw_feats = torch.stack([
        torch.tensor(math.log1p(max(0.0, tot_scan_bytes)), dtype=dtype, device=device),
        torch.log1p(tot_build_bytes.clamp(min=0.0)),
        torch.log1p(tot_probe_bytes.clamp(min=0.0)),
        torch.log1p(tot_d2h_bytes.clamp(min=0.0)),
        torch.log1p(tot_nl_pairs.clamp(min=0.0)),
        torch.log1p(max_loops_t.clamp(min=0.0)),
        torch.log1p(white_ms.clamp(min=0.0)),
        torch.log1p(avg_width.clamp(min=0.0)),
        mean_q,
        mean_sw,
        mean_f,
        vram_ratio,
        w_ratio,
        one,
    ])
    if use_residual and hasattr(cost_model, "feat_std") and hasattr(cost_model, "feat_mean"):
        aligned_feats = torch.where(cost_model.feat_std < 1e-3, cost_model.feat_mean, raw_feats)
        total_ms = cost_model.forward(white_ms, aligned_feats)
    else:
        total_ms = cost_model.forward(white_ms, raw_feats) if use_residual else white_ms

    return {
        "total_ms": total_ms,
        "log_total_ms": torch.log1p(total_ms.clamp(min=0.0)),
        "white_ms": white_ms,
        "peak_vram_mib": peak_vram,
        "card_memo": card_memo,
    }


def continuous_block_directional_derivs(
    graph: QueryGraph,
    anchor: DiscretePlan,
    pert_records: list[dict[str, Any]],
    estimator: DiffCardinalityEstimator,
    cost_model: Any,
    *,
    block: str,
    logit_scale: float = 1.2,
    temperature: float = 1.0,
) -> torch.Tensor | None:
    """用二阶自动微分（create_graph=True）计算锚点连续梯度 g_θ(φ_m) 在变量块扰动集上的方向投影。

    适用于同树拓扑的连续变量块（device / algo_dir）：
        D_v^{cont} f̂_θ(φ_m) = <∇_{φ_b} log(1+Ĉ_θ(φ_m)), Δφ_{v,b}> / ||Δφ_{v,b}||_2
    对 θ 全程可导（∇_θ D_v^{cont} 精确非零）。
    """
    if block not in ("device", "algo_dir") or not pert_records:
        return None
    st = ContinuousPlanState.from_discrete_plan(graph, anchor, logit_scale=logit_scale)
    out = evaluate_continuous_plan(
        graph,
        st,
        estimator,
        cost_model,
        temperature=temperature,
        hard=False,
        workers_override=anchor.workers,
        pinned_threshold_mib=anchor.pinned_threshold_mib,
    )
    f_log = torch.log1p(out["total_ms"].clamp(min=0.0))

    if block == "device":
        params = [st.scan_device_logits, st.join_device_logits]
        if graph.has_aggregation:
            params.append(st.preagg_device_logit)
    else:
        params = [st.join_direction_logits, st.join_algo_cpu_logits, st.join_device_logits]

    grads = torch.autograd.grad(f_log, params, create_graph=True, allow_unused=True)
    # 将各参数梯度拼为与 _plan_block_coords 同序的一维向量，并除以 sigmoid'(logit_scale) 还原概率空间梯度
    s_prime = float(torch.sigmoid(torch.tensor(logit_scale)) * (1.0 - torch.sigmoid(torch.tensor(logit_scale))))
    inv_sp = 1.0 / max(s_prime, 1e-4)

    g_parts: list[torch.Tensor] = []
    for p, g in zip(params, grads):
        if g is None:
            g_parts.append(torch.zeros_like(p).reshape(-1))
        else:
            g_parts.append((g * inv_sp).reshape(-1))
    g_vec = torch.cat(g_parts, dim=0)

    projs: list[torch.Tensor] = []
    for pr in pert_records:
        dvec = torch.tensor(pr["delta_vec"], dtype=g_vec.dtype, device=g_vec.device)
        if dvec.numel() != g_vec.numel():
            return None
        eps = max(float(pr["step_size"]), 1e-6)
        projs.append(torch.dot(g_vec, dvec) / eps)
    return torch.stack(projs)


# =============================================================================
# 5. 四类公平训练目标实现（§7.2、§11.3 第 4 步）
# =============================================================================


def _block_direction_loss(
    d_pred: torch.Tensor,
    d_true: torch.Tensor,
    *,
    lambda_mag: float = 0.15,
    scale_compress: float = 0.60,
    w_sign_hinge: float = 0.35,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, float]:
    """按变量块计算有界方向保真损失（压缩余弦对齐 + 尺度不变对数幅值校准 + 边界符号惩罚）。

    设计依据：
    - 先用 tanh(d / scale_compress) 对极端 10s 超时斜率做平滑有界压缩，避免单条超大惩罚样本
      将块内余弦推近 +1.0 而淹没真正的决策边界符号反转（如 NestedLoop -> Hash）；
    - 对每条可判定方向施加温和的平滑符号边界项 softplus(-sign(d*) * d_pred / 0.15)，
      确保在 K=1 退化块与 K>=2 混合块上均有非零方向梯度。
    """
    k = int(d_pred.numel())
    assert k == int(d_true.numel()) and k >= 1
    sc = max(float(scale_compress), 0.1)
    dp_c = torch.tanh(d_pred / sc)
    dt_c = torch.tanh(d_true / sc)

    if k >= 2:
        p_norm = torch.sqrt((dp_c * dp_c).sum() + eps * eps)
        t_norm = torch.sqrt((dt_c * dt_c).sum() + eps * eps)
        cos = (dp_c * dt_c).sum() / (p_norm * t_norm)
        cos_loss = 1.0 - cos
        cos_val = float(cos.detach().item())
        p_raw_n = torch.sqrt((d_pred * d_pred).sum() + eps * eps)
        t_raw_n = torch.sqrt((d_true * d_true).sum() + eps * eps)
        mag_loss = (torch.log1p(p_raw_n) - torch.log1p(t_raw_n)).pow(2)
    else:
        sign_t = torch.sign(d_true[0])
        soft_cos = dp_c[0] * sign_t
        cos_loss = 1.0 - soft_cos
        cos_val = 1.0 if float((d_pred[0] * d_true[0]).item()) > 0 else (-1.0 if float((d_pred[0] * d_true[0]).item()) < 0 else 0.0)
        mag_loss = (torch.log1p(d_pred[0].abs()) - torch.log1p(d_true[0].abs())).pow(2)

    # 边界符号保真项：当预测方向与真实方向异号或过于接近 0 时施加强梯度修正
    sign_hinge = F.softplus(-(torch.sign(d_true) * d_pred) / 0.15).mean()
    return cos_loss + lambda_mag * mag_loss + w_sign_hinge * sign_hinge, cos_val


def compute_stage10_objective_loss(
    objective: str,
    estimator: DiffCardinalityEstimator,
    cost_model: Any,
    *,
    qerr_loss: torch.Tensor,
    anchors: list[dict[str, Any]],
    use_residual: bool = True,
    lambda_mag: float = 0.15,
    w_qerr_reg: float = 0.25,
    w_cont_grad: float = 0.25,
    tau_decision: float = 0.25,
    block_weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """统一计算阶段 10 四类训练目标的损失与可追溯诊断指标。

    anchors 中每条记录格式：
        {
            "query_id": str,
            "graph": QueryGraph,
            "anchor_plan": DiscretePlan,
            "anchor_med_ms": float,
            "perturbations": [
                {
                    "block": str,
                    "name": str,
                    "plan": DiscretePlan,
                    "step_size": float,
                    "delta_vec": list[float],
                    "pert_med_ms": float,
                    "delta_log": float,
                    "dir_deriv": float,
                    "determinate": bool,
                }, ...
            ]
        }
    """
    if objective not in TRAINING_OBJECTIVES:
        raise ValueError(f"Unknown objective: {objective}")

    if objective == "q_error" or not anchors:
        qv = float(qerr_loss.detach().item())
        return qerr_loss, {"qerr_loss": qv, "total_loss": qv}

    bw = block_weights or {"device": 1.0, "algo_dir": 1.2, "structure": 1.2, "residency": 1.0}
    dtype = qerr_loss.dtype
    device = qerr_loss.device

    # 所有非 q_error 目标共享完全相同的锚点 + 扰动计划前向求值（保证同算力与同数据访问）
    val_losses: list[torch.Tensor] = []
    dec_losses: list[torch.Tensor] = []
    dir_losses: list[torch.Tensor] = []
    cont_losses: list[torch.Tensor] = []
    fallback_val_losses: list[torch.Tensor] = []
    cos_by_block: dict[str, list[float]] = {b: [] for b in PERTURBATION_BLOCKS}

    for anc in anchors:
        g: QueryGraph = anc["graph"]
        a_plan: DiscretePlan = anc["anchor_plan"]
        perts: list[dict[str, Any]] = anc["perturbations"]
        if not perts:
            continue

        a_eval = evaluate_discrete_plan_diff(g, a_plan, estimator, cost_model, use_residual=use_residual)
        a_pred_log = a_eval["log_total_ms"]
        a_true_log = torch.tensor(math.log1p(max(0.0, float(anc["anchor_med_ms"]))), dtype=dtype, device=device)

        p_pred_logs: list[torch.Tensor] = []
        p_true_logs: list[torch.Tensor] = []
        for pr in perts:
            pe = evaluate_discrete_plan_diff(g, pr["plan"], estimator, cost_model, use_residual=use_residual)
            p_pred_logs.append(pe["log_total_ms"])
            p_true_logs.append(torch.tensor(math.log1p(max(0.0, float(pr["pert_med_ms"]))), dtype=dtype, device=device))

        if objective == "cost_value":
            val_losses.append(F.smooth_l1_loss(a_pred_log, a_true_log, beta=0.35))
            for pl, tl in zip(p_pred_logs, p_true_logs):
                val_losses.append(F.smooth_l1_loss(pl, tl, beta=0.35))

        elif objective == "naive_decision":
            # 候选集 = {anchor} U {perts}，对 soft-argmin 期望真实对数耗时遗憾度直接反传
            all_pred = torch.stack([a_pred_log, *p_pred_logs])
            all_true = torch.stack([a_true_log, *p_true_logs])
            probs = F.softmax(-all_pred / max(float(tau_decision), 0.05), dim=0)
            exp_true = (probs * all_true).sum()
            best_true = all_true.min()
            dec_losses.append((exp_true - best_true).clamp(min=0.0))

        elif objective == "direction_fidelity":
            # 按变量块分组：可判定方向入方向保真损失，不可判定方向按 §7.2 回退至值误差
            by_blk_det: dict[str, tuple[list[torch.Tensor], list[float], list[dict[str, Any]]]] = {}
            for pr, pl, tl in zip(perts, p_pred_logs, p_true_logs):
                if pr["determinate"]:
                    blk = pr["block"]
                    eps = max(float(pr["step_size"]), 1e-6)
                    pred_dd = (pl - a_pred_log) / eps
                    by_blk_det.setdefault(blk, ([], [], []))
                    by_blk_det[blk][0].append(pred_dd)
                    by_blk_det[blk][1].append(float(pr["dir_deriv"]))
                    by_blk_det[blk][2].append(pr)
                else:
                    fallback_val_losses.append(F.smooth_l1_loss(pl, tl, beta=0.35))

            for blk, (pred_list, true_list, pr_list) in by_blk_det.items():
                w_b = float(bw.get(blk, 1.0))
                d_pred = torch.stack(pred_list)
                d_true = torch.tensor(true_list, dtype=dtype, device=device)
                bloss, cos_v = _block_direction_loss(d_pred, d_true, lambda_mag=lambda_mag)
                dir_losses.append(w_b * bloss)
                cos_by_block[blk].append(cos_v)

                # 对同树连续块（device / algo_dir）同步加入二阶连续梯度方向对齐（§7.2）
                if w_cont_grad > 0.0 and blk in ("device", "algo_dir"):
                    cont_d = continuous_block_directional_derivs(
                        g, a_plan, pr_list, estimator, cost_model, block=blk,
                    )
                    if cont_d is not None and torch.isfinite(cont_d).all():
                        closs, _ = _block_direction_loss(cont_d, d_true, lambda_mag=lambda_mag)
                        cont_losses.append(w_b * closs)

    metrics: dict[str, float] = {"qerr_loss": float(qerr_loss.detach().item())}
    if objective == "cost_value":
        v_term = torch.stack(val_losses).mean() if val_losses else torch.zeros((), dtype=dtype, device=device)
        total = v_term + w_qerr_reg * qerr_loss
        metrics["val_loss"] = float(v_term.detach().item())
    elif objective == "naive_decision":
        d_term = torch.stack(dec_losses).mean() if dec_losses else torch.zeros((), dtype=dtype, device=device)
        total = 2.0 * d_term + w_qerr_reg * qerr_loss
        metrics["dec_regret_loss"] = float(d_term.detach().item())
    else:
        dir_term = torch.stack(dir_losses).mean() if dir_losses else torch.zeros((), dtype=dtype, device=device)
        cont_term = torch.stack(cont_losses).mean() if cont_losses else torch.zeros((), dtype=dtype, device=device)
        fb_term = torch.stack(fallback_val_losses).mean() if fallback_val_losses else torch.zeros((), dtype=dtype, device=device)
        total = dir_term + w_cont_grad * cont_term + 0.15 * fb_term + w_qerr_reg * qerr_loss
        metrics["dir_loss"] = float(dir_term.detach().item())
        metrics["cont_grad_loss"] = float(cont_term.detach().item())
        metrics["fallback_val_loss"] = float(fb_term.detach().item())
        for blk, cs in cos_by_block.items():
            if cs:
                metrics[f"cos_{blk}"] = float(statistics.median(cs))

    metrics["total_loss"] = float(total.detach().item())
    return total, metrics


@torch.no_grad()
def evaluate_direction_metrics(
    estimator: DiffCardinalityEstimator,
    cost_model: Any,
    anchors: list[dict[str, Any]],
    *,
    use_residual: bool = True,
) -> dict[str, Any]:
    """评估估计器在给定锚点-扰动集上的分块方向余弦、符号一致率与计划排序遗憾度。"""
    estimator.eval()
    by_block_cos: dict[str, list[float]] = {b: [] for b in PERTURBATION_BLOCKS}
    all_sign_hits = 0
    all_sign_tot = 0
    by_block_sign: dict[str, list[int]] = {b: [] for b in PERTURBATION_BLOCKS}
    anchor_regrets: list[float] = []
    val_errs: list[float] = []
    dir_corrs: list[tuple[float, float]] = []  # (abs_val_err, dir_cos)

    for anc in anchors:
        g: QueryGraph = anc["graph"]
        a_plan: DiscretePlan = anc["anchor_plan"]
        perts: list[dict[str, Any]] = anc["perturbations"]
        if not perts:
            continue

        a_pred = float(evaluate_discrete_plan_diff(g, a_plan, estimator, cost_model, use_residual=use_residual)["total_ms"].item())
        a_pred_log = math.log1p(max(0.0, a_pred))
        a_true = float(anc["anchor_med_ms"])
        a_true_log = math.log1p(max(0.0, a_true))

        cand_preds = [a_pred]
        cand_trues = [a_true]
        anc_val_errs = [abs(a_pred_log - a_true_log)]

        by_blk: dict[str, tuple[list[float], list[float]]] = {}
        for pr in perts:
            p_pred = float(evaluate_discrete_plan_diff(g, pr["plan"], estimator, cost_model, use_residual=use_residual)["total_ms"].item())
            p_pred_log = math.log1p(max(0.0, p_pred))
            p_true = float(pr["pert_med_ms"])
            cand_preds.append(p_pred)
            cand_trues.append(p_true)
            anc_val_errs.append(abs(p_pred_log - math.log1p(max(0.0, p_true))))

            if pr["determinate"]:
                eps = max(float(pr["step_size"]), 1e-6)
                pred_dd = (p_pred_log - a_pred_log) / eps
                true_dd = float(pr["dir_deriv"])
                hit = 1 if (pred_dd * true_dd > 0) else 0
                all_sign_hits += hit
                all_sign_tot += 1
                by_block_sign[pr["block"]].append(hit)
                by_blk.setdefault(pr["block"], ([], []))
                by_blk[pr["block"]][0].append(pred_dd)
                by_blk[pr["block"]][1].append(true_dd)

        best_pred_idx = int(np.argmin(cand_preds))
        best_true_ms = max(1e-3, min(cand_trues))
        anchor_regrets.append(cand_trues[best_pred_idx] / best_true_ms)
        mean_ve = float(statistics.mean(anc_val_errs))
        val_errs.append(mean_ve)

        anc_cos_vals: list[float] = []
        for blk, (pl, tl) in by_blk.items():
            if len(pl) >= 2:
                pv = np.asarray(pl, dtype=np.float64)
                tv = np.asarray(tl, dtype=np.float64)
                denom = float(np.linalg.norm(pv) * np.linalg.norm(tv))
                c = float(np.dot(pv, tv) / denom) if denom > 1e-12 else 0.0
            else:
                c = 1.0 if (pl[0] * tl[0] > 0) else -1.0
            by_block_cos[blk].append(c)
            anc_cos_vals.append(c)
        if anc_cos_vals:
            dir_corrs.append((mean_ve, float(statistics.mean(anc_cos_vals))))

    all_cos = [c for cs in by_block_cos.values() for c in cs]
    spearman_val_dir: float | None = None
    if len(dir_corrs) >= 4:
        xs = np.array([x for x, _ in dir_corrs], dtype=np.float64)
        ys = np.array([y for _, y in dir_corrs], dtype=np.float64)
        rx = np.argsort(np.argsort(xs)).astype(np.float64)
        ry = np.argsort(np.argsort(ys)).astype(np.float64)
        if float(np.std(rx)) > 1e-9 and float(np.std(ry)) > 1e-9:
            spearman_val_dir = float(np.corrcoef(rx, ry)[0, 1])

    def _quant(xs: list[float]) -> dict[str, Any]:
        if not xs:
            return {"n": 0}
        s = sorted(xs)
        return {
            "n": len(s),
            "mean": round(float(statistics.mean(s)), 4),
            "median": round(float(statistics.median(s)), 4),
            "p25": round(float(s[int(0.25 * (len(s) - 1))]), 4),
            "p75": round(float(s[int(0.75 * (len(s) - 1))]), 4),
        }

    return {
        "overall_cosine": _quant(all_cos),
        "by_block_cosine": {b: _quant(cs) for b, cs in by_block_cos.items() if cs},
        "sign_agreement": round(all_sign_hits / all_sign_tot, 4) if all_sign_tot else None,
        "sign_hits": all_sign_hits,
        "sign_total": all_sign_tot,
        "by_block_sign": {
            b: round(sum(hs) / len(hs), 4)
            for b, hs in by_block_sign.items()
            if hs
        },
        "candidate_top1_regret": _quant(anchor_regrets),
        "plan_log_mae": round(float(statistics.mean(val_errs)), 4) if val_errs else None,
        "spearman_val_err_vs_dir_cos": round(spearman_val_dir, 4) if spearman_val_dir is not None else None,
    }


# =============================================================================
# 6. 主动采样选择器：后验梯度方差 + 决策边界邻近度（§7.4、§11.3 第 6 步）
# =============================================================================


def score_perturbation_uncertainty(
    estimator: DiffCardinalityEstimator,
    cost_model: Any,
    anchors: list[dict[str, Any]],
    *,
    n_mc: int = 8,
    weight_noise_std: float = 0.03,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """无标签估计每个候选扰动对的后验方向不确定度（仅用当前模型前向，绝不读取真实耗时 C*）。

    分数 = 后验方向导数标准差（参数微扰集成） + 边界邻近奖励 exp(-|d_mean| / 0.35)。
    高分样本代表“估计器在决策边界附近方向最不确定”的高信息量配对。
    """
    rng = torch.Generator().manual_seed(seed)
    base_state = {k: v.detach().clone() for k, v in estimator.state_dict().items()}
    estimator.eval()

    # 收集所有 (anc_idx, pert_idx)
    flat_items: list[tuple[int, int]] = [
        (ai, pi)
        for ai, anc in enumerate(anchors)
        for pi in range(len(anc["perturbations"]))
    ]
    if not flat_items:
        return []

    samples = np.zeros((n_mc, len(flat_items)), dtype=np.float64)
    with torch.no_grad():
        for m in range(n_mc):
            if m > 0:
                noisy = {}
                for k, v in base_state.items():
                    if k.startswith("net.") and v.is_floating_point():
                        noise = torch.randn(v.shape, generator=rng, dtype=v.dtype) * weight_noise_std
                        noisy[k] = v + noise
                    else:
                        noisy[k] = v
                estimator.load_state_dict(noisy)
            else:
                estimator.load_state_dict(base_state)

            anc_cache: dict[int, float] = {}
            for col, (ai, pi) in enumerate(flat_items):
                anc = anchors[ai]
                g = anc["graph"]
                if ai not in anc_cache:
                    a_ms = float(evaluate_discrete_plan_diff(g, anc["anchor_plan"], estimator, cost_model)["total_ms"].item())
                    anc_cache[ai] = math.log1p(max(0.0, a_ms))
                pr = anc["perturbations"][pi]
                p_ms = float(evaluate_discrete_plan_diff(g, pr["plan"], estimator, cost_model)["total_ms"].item())
                eps = max(float(pr["step_size"]), 1e-6)
                samples[m, col] = (math.log1p(max(0.0, p_ms)) - anc_cache[ai]) / eps

    estimator.load_state_dict(base_state)

    scored: list[dict[str, Any]] = []
    for col, (ai, pi) in enumerate(flat_items):
        vals = samples[:, col]
        mean_d = float(np.mean(vals))
        std_d = float(np.std(vals))
        sign_flip_prob = float(min(np.mean(vals > 0), np.mean(vals < 0)) * 2.0)  # in [0, 1]
        boundary_bonus = float(math.exp(-abs(mean_d) / 0.35))
        score = std_d + 0.5 * sign_flip_prob + 0.35 * boundary_bonus
        anc = anchors[ai]
        pr = anc["perturbations"][pi]
        scored.append({
            "anchor_idx": ai,
            "pert_idx": pi,
            "query_id": anc["query_id"],
            "block": pr["block"],
            "name": pr["name"],
            "mean_pred_dd": mean_d,
            "posterior_std": std_d,
            "sign_flip_rate": sign_flip_prob,
            "uncertainty_score": score,
        })
    return scored


def select_active_subset(
    anchors: list[dict[str, Any]],
    *,
    budget_pairs: int,
    mode: str = "active_grad_var",
    scored_items: list[dict[str, Any]] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """按固定配对预算从候选池选取子集（随机固定预算 vs 后验梯度方差主动采样，含块均衡约束）。"""
    all_pairs = [
        (ai, pi)
        for ai, anc in enumerate(anchors)
        for pi in range(len(anc["perturbations"]))
    ]
    k = min(max(0, int(budget_pairs)), len(all_pairs))
    if k == 0:
        return []

    if mode == "random":
        rng = np.random.default_rng(seed)
        chosen_idx = rng.choice(len(all_pairs), size=k, replace=False).tolist()
        chosen = {all_pairs[i] for i in chosen_idx}
    elif mode == "active_grad_var":
        assert scored_items is not None
        # D-最优风格多样化贪心：高不确定度优先，同时对已覆盖 (query, block) 施加温和衰减防单查询垄断
        remaining = list(scored_items)
        qb_counts: dict[tuple[str, str], int] = {}
        chosen_list: list[tuple[int, int]] = []
        while len(chosen_list) < k and remaining:
            best_pos = 0
            best_val = -1e9
            for idx, it in enumerate(remaining):
                c = qb_counts.get((it["query_id"], it["block"]), 0)
                eff = it["uncertainty_score"] / (1.0 + 0.35 * c)
                if eff > best_val:
                    best_val = eff
                    best_pos = idx
            pick = remaining.pop(best_pos)
            chosen_list.append((pick["anchor_idx"], pick["pert_idx"]))
            qb_key = (pick["query_id"], pick["block"])
            qb_counts[qb_key] = qb_counts.get(qb_key, 0) + 1
        chosen = set(chosen_list)
    else:
        raise ValueError(f"Unknown sampling mode: {mode}")

    subset: list[dict[str, Any]] = []
    for ai, anc in enumerate(anchors):
        kept = [pr for pi, pr in enumerate(anc["perturbations"]) if (ai, pi) in chosen]
        if kept:
            subset.append({**anc, "perturbations": kept})
    return subset
