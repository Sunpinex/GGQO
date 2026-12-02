# -*- coding: utf-8 -*-
"""阶段 9：联合连续梯度搜索器、强解耦/小子图参照与安全注入执行引擎。

对应《实验设计》§0.3 步骤 4–6、§4、§9.3、§9.7 与 §11.3 阶段 9：
- 在阶段 8 的联合连续表示 ContinuousPlanState(φ) 上，使用阶段 8 v2 可微基数估计器
  与阶段 6 冻结灰盒代价模型（白盒 + 513 参数残差 MLP）进行多起点退火梯度搜索；
- 支持按变量块开关（device / residency / structure / direction / algo / fusion）
  逐步覆盖 §11.3 第 1–6 步，所有子步骤复用同一模型、同一接口与同一能力/显存硬门控；
- 离散化投影后执行硬显存复核与有界离散坐标局部精化，记录精确松弛–离散间隙；
- 提供强解耦基线（StrongDecoupledSearcher）与小图穷举参照（ExhaustiveSubgraphReference）；
- 提供 PlanInjector：通过 ggqo.plan.v1 -> pg_strom.device_map 完成轻量 EXPLAIN 预检、
  实机执行、结果摘要核对及确定性同估计器原生回退，并分项记录搜索/预检/规划/执行耗时。
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from .costmodel import GreyBoxHeteroCostModel, load_hardware_config
from .estimator import (
    DiffCardinalityEstimator,
    evaluate_continuous_plan,
    evaluate_discrete_plan,
)
from .plan import (
    fusion_map,
    logical_plan,
    partition_scan_aliases,
    placement_mismatches,
    summarize,
    target_device_map,
)
from .representation import (
    DecodeLimits,
    DiscretePlan,
    JoinTreeNode,
    QueryGraph,
    ContinuousPlanState,
    check_decode_limits,
    decode_binary_plan,
    legal_perturbations,
    validate_discrete_plan,
    worker_one_hot,
)

if TYPE_CHECKING:
    from .config import Env

ALL_SEARCH_BLOCKS: frozenset[str] = frozenset({
    "device",
    "residency",
    "structure",
    "direction",
    "algo",
    "fusion",
})


def load_stage9_models(
    hw_path: str | Path,
    residual_ckpt_path: str | Path,
    card_ckpt_path: str | Path,
    *,
    use_residual: bool = True,
) -> tuple[GreyBoxHeteroCostModel, DiffCardinalityEstimator, dict[str, Any]]:
    """加载阶段 6 冻结灰盒代价模型（含 513 参数残差网）与阶段 8 v2 基数估计器。"""
    hw = load_hardware_config(hw_path)
    cost_model = GreyBoxHeteroCostModel(hw, use_residual=use_residual)
    if use_residual and Path(residual_ckpt_path).exists():
        res_ckpt = torch.load(residual_ckpt_path, map_location="cpu", weights_only=False)
        cost_model.load_state_dict(res_ckpt["state_dict"])
    cost_model.eval()
    for p in cost_model.parameters():
        p.requires_grad_(False)

    estimator, est_meta = DiffCardinalityEstimator.load_checkpoint(card_ckpt_path)
    estimator.eval()
    for p in estimator.parameters():
        p.requires_grad_(False)
    return cost_model, estimator, est_meta


@dataclass(frozen=True)
class SearchConfig:
    """联合搜索超参数与预算配置（所有对照臂共用固定上限，避免事后调预算）。"""
    restarts: int = 6
    steps_per_restart: int = 50
    lr: float = 0.18
    tau_start: float = 1.5
    tau_end: float = 0.25
    gumbel_explore_frac: float = 0.4
    eval_hard_every: int = 5
    local_refine_max_steps: int = 40
    top_k_candidates: int = 4
    workers: int = 0
    pinned_threshold_mib: float = 0.0
    single_gpu_multipass: bool = False
    use_residual: bool = True
    active_blocks: frozenset[str] = ALL_SEARCH_BLOCKS
    tree_style: str = "bushy"
    include_left_deep_fallback: bool = True
    seed: int = 42
    limits: DecodeLimits = field(default_factory=DecodeLimits)


@dataclass
class CandidatePlan:
    """已通过合法性与显存复核的候选离散计划及模型评分明细。"""
    plan: DiscretePlan
    total_ms: float
    white_ms: float
    residual_delta: float
    op_ms: float
    xfer_ms: float
    multipass_ms: float
    mem_barrier_ms: float
    peak_vram_mib: float
    root_pred_rows: float
    memory_check: dict[str, Any]
    source: str
    signature: str
    soft_ms_at_origin: float | None = None


@dataclass
class JointSearchOutput:
    """单条查询联合搜索的完整输出与诊断指标。"""
    query_id: str
    best: CandidatePlan
    candidates: list[CandidatePlan]
    search_ms: float
    gradient_ms: float
    local_refine_ms: float
    relaxed_best_ms: float
    pre_refine_hard_ms: float
    post_refine_hard_ms: float
    relaxation_gap: float
    local_refine_gain_pct: float
    candidates_evaluated: int
    rejected_illegal: int
    rejected_memory: int
    local_refine_steps: int
    limits_ok: bool
    spanning_trees: int
    restarts_summary: list[dict[str, Any]]


def _target_plan_sig(dplan: DiscretePlan) -> str:
    """不含 fusion 位的可执行结构指纹，用于局部精化挑选互不重复的起点盆地。"""
    parts: list[str] = []

    def _walk(nd: JoinTreeNode) -> None:
        if nd.is_leaf:
            parts.append(f"L:{nd.aliases[0]}:{nd.device}:{nd.residency}")
        else:
            assert nd.outer is not None and nd.inner is not None
            parts.append("(")
            _walk(nd.outer)
            parts.append(f"|{nd.device}:{nd.algorithm}|")
            _walk(nd.inner)
            parts.append(")")

    _walk(dplan.root)
    return "".join(parts) + f"#P:{dplan.preagg_device}#W:{dplan.workers}"


def plan_signature(dplan: DiscretePlan) -> str:
    """用于候选去重的高速结构指纹（无需序列化整个 dict）。"""
    parts: list[str] = []

    def _walk(nd: JoinTreeNode) -> None:
        if nd.is_leaf:
            parts.append(f"L:{nd.aliases[0]}:{nd.device}:{nd.residency}")
        else:
            assert nd.outer is not None and nd.inner is not None
            parts.append("(")
            _walk(nd.outer)
            parts.append(f"|{nd.device}:{nd.algorithm}:{int(nd.fused_with_outer)}|")
            _walk(nd.inner)
            parts.append(")")

    _walk(dplan.root)
    return "".join(parts) + f"#P:{dplan.preagg_device}#W:{dplan.workers}#M:{dplan.pinned_threshold_mib:.2f}"


def _compute_edge_priors(
    graph: QueryGraph,
    card_cache: dict[tuple[str, ...], float],
) -> np.ndarray:
    """仅利用单表基数缓存与阶段 8 估计器计算 2 表连接选择性先验（零真值泄漏）。"""
    edges = sorted(graph.predicates.keys())
    if not edges:
        return np.zeros((0,), dtype=np.float32)

    raw = np.zeros((len(edges),), dtype=np.float64)
    for k, (u, v) in enumerate(edges):
        au, av = graph.relations[u], graph.relations[v]
        key = tuple(sorted((au, av)))
        c_uv = float(card_cache.get(key, max(1.0, graph.rows.get(au, 1.0) * graph.rows.get(av, 1.0))))
        r_u = max(1.0, float(graph.rows.get(au, 1.0)))
        r_v = max(1.0, float(graph.rows.get(av, 1.0)))
        # 输出越少、且越能过滤大表连接的边优先合并；避免多对多膨胀边优先合并
        score = -math.log1p(c_uv) + 0.35 * math.log1p(min(r_u, r_v))
        if not graph.can_scan_on_gpu(au) or not graph.can_scan_on_gpu(av):
            # TOAST 禁 GPU 表轻微延后合并，减少污染 GPU 外侧流水线
            score -= 1.2
        raw[k] = score

    if len(raw) > 1 and np.std(raw) > 1e-6:
        raw = (raw - np.mean(raw)) / np.std(raw)
        raw = np.clip(raw, -2.0, 2.0) * 0.9
    else:
        raw = np.zeros_like(raw)
    return raw.astype(np.float32)


def _apply_active_blocks(state: ContinuousPlanState, active_blocks: frozenset[str]) -> list[torch.nn.Parameter]:
    """按变量块开关冻结未激活参数，确保 §11.3 分步验证与强解耦严格受控。"""
    block_map: dict[str, list[torch.nn.Parameter]] = {
        "structure": [state.edge_logits],
        "device": [state.scan_device_logits, state.join_device_logits, state.preagg_device_logit],
        "direction": [state.join_direction_logits],
        "algo": [state.join_algo_gpu_logits, state.join_algo_cpu_logits],
        "residency": [state.residency_logits],
        "fusion": [state.fusion_logits],
    }
    # 并行度沿用阶段 7 已确认的外部规则（§11.3），不混入连续梯度以避免归因混淆
    state.parallel_logits.requires_grad_(False)
    opt_params: list[torch.nn.Parameter] = []
    for blk, plist in block_map.items():
        enabled = blk in active_blocks
        for p in plist:
            if blk == "residency" and float(state.residency_cache_mask.sum().item()) <= 0.0:
                p.requires_grad_(False)
            else:
                p.requires_grad_(enabled)
                if enabled and p.numel() > 0:
                    opt_params.append(p)
    return opt_params


def _init_restart_state(
    graph: QueryGraph,
    edge_priors: np.ndarray,
    restart_idx: int,
    cfg: SearchConfig,
    rng: np.random.Generator,
    init_plan: DiscretePlan | None = None,
) -> ContinuousPlanState:
    """构造多起点初始连续状态（包含热启动、基数先验起点与随机探索起点）。"""
    if init_plan is not None:
        state = ContinuousPlanState.from_discrete_plan(graph, init_plan, logit_scale=3.0)
        with torch.no_grad():
            # 在激活块上加微扰打破对称零梯度；冻结块保持 init_plan 精确不变
            if "device" in cfg.active_blocks:
                if restart_idx == 0:
                    state.scan_device_logits.fill_(1.2)
                    state.join_device_logits.fill_(1.2)
                    state.preagg_device_logit.fill_(1.0 if graph.gpu_preaggregation_allowed else -3.0)
                elif restart_idx == 1:
                    state.scan_device_logits.fill_(-1.0)
                    state.join_device_logits.fill_(-1.0)
                    state.preagg_device_logit.fill_(-1.0)
                else:
                    state.scan_device_logits.copy_(torch.tensor(rng.normal(0.3, 1.2, size=state.n), dtype=torch.float32))
                    if state.n_joins > 0:
                        state.join_device_logits.copy_(torch.tensor(rng.normal(0.3, 1.2, size=state.n_joins), dtype=torch.float32))
            if "residency" in cfg.active_blocks and float(state.residency_cache_mask.sum().item()) > 0.0:
                val = 1.0 if restart_idx % 2 == 0 else -1.0
                state.residency_logits.fill_(val)
            if "fusion" in cfg.active_blocks and state.n_joins > 0:
                state.fusion_logits.fill_(1.5 if restart_idx % 2 == 0 else -0.5)
            if "structure" in cfg.active_blocks and state.m > 0 and restart_idx > 0:
                noise = torch.tensor(rng.normal(0.0, 0.8, size=state.m), dtype=torch.float32)
                state.edge_logits.add_(noise)
            if "direction" in cfg.active_blocks and state.n_joins > 0 and restart_idx > 0:
                state.join_direction_logits.copy_(torch.tensor(rng.normal(-0.3, 0.8, size=state.n_joins), dtype=torch.float32))
            if "algo" in cfg.active_blocks and state.n_joins > 0:
                state.join_algo_cpu_logits[:, 0] = 2.5
                state.join_algo_cpu_logits[:, 1] = 0.0
                state.join_algo_cpu_logits[:, 2] = -4.5
            # 锁定 workers
            state.parallel_logits.fill_(-4.0)
            w_idx = 0 if cfg.workers <= 0 else 1
            state.parallel_logits[w_idx] = 4.0
        return state

    state = ContinuousPlanState(graph)
    with torch.no_grad():
        if state.m > 0:
            if restart_idx in (0, 1):
                state.edge_logits.copy_(torch.tensor(edge_priors, dtype=torch.float32))
            elif restart_idx == 2:
                # 纯选择性偏置 + 轻扰动
                state.edge_logits.copy_(torch.tensor(edge_priors * 1.4 + rng.normal(0.0, 0.25, size=state.m), dtype=torch.float32))
            elif restart_idx == cfg.restarts - 1 and cfg.restarts >= 4:
                # 全随机探索起点，覆盖非先验浓密树盆地
                state.edge_logits.copy_(torch.tensor(rng.uniform(-1.5, 1.5, size=state.m), dtype=torch.float32))
            else:
                state.edge_logits.copy_(torch.tensor(edge_priors + rng.normal(0.0, 0.9, size=state.m), dtype=torch.float32))

        if restart_idx == 0:
            # 起点 0：深 GPU 融合盆地（避免 w=2 下初始梯度滑入全 CPU 局部极小）
            state.scan_device_logits.fill_(2.8)
            if state.n_joins > 0:
                state.join_device_logits.fill_(2.8)
                state.join_direction_logits.fill_(-0.6)
                state.fusion_logits.fill_(2.2)
            state.preagg_device_logit.fill_(2.0 if graph.gpu_preaggregation_allowed else -3.0)
        elif restart_idx == 1:
            # 起点 1：偏 CPU / 混合盆地
            state.scan_device_logits.fill_(-1.2)
            if state.n_joins > 0:
                state.join_device_logits.fill_(-1.2)
                state.join_direction_logits.fill_(-0.6)
                state.fusion_logits.fill_(1.0)
            state.preagg_device_logit.fill_(-1.5)
        elif restart_idx == 2:
            # 起点 2：中性设备 + 自由方向（让梯度决定所有构建侧交换）
            state.scan_device_logits.fill_(0.4)
            if state.n_joins > 0:
                state.join_device_logits.fill_(0.4)
                state.join_direction_logits.fill_(0.0)
                state.fusion_logits.fill_(1.5)
            state.preagg_device_logit.fill_(0.5 if graph.gpu_preaggregation_allowed else -3.0)
        else:
            state.scan_device_logits.copy_(torch.tensor(rng.normal(0.4, 1.2, size=state.n), dtype=torch.float32))
            if state.n_joins > 0:
                state.join_device_logits.copy_(torch.tensor(rng.normal(0.4, 1.2, size=state.n_joins), dtype=torch.float32))
                state.join_direction_logits.copy_(torch.tensor(rng.normal(-0.3, 0.8, size=state.n_joins), dtype=torch.float32))
                state.fusion_logits.copy_(torch.tensor(rng.normal(1.2, 0.8, size=state.n_joins), dtype=torch.float32))
            state.preagg_device_logit.fill_(float(rng.normal(0.2, 1.0)) if graph.gpu_preaggregation_allowed else -3.0)

        # CPU 算法平滑先验：默认偏 Hash，同时允许索引键上的 NestedLoop 通过梯度与局部精化自然涌现
        if state.n_joins > 0:
            state.join_algo_cpu_logits[:, 0] = 1.8
            state.join_algo_cpu_logits[:, 1] = -1.5
            state.join_algo_cpu_logits[:, 2] = -1.2
            state.join_algo_gpu_logits[:, 0] = 3.0
            state.join_algo_gpu_logits[:, 1] = -3.0

        # 驻留初始化（仅对 cache_available_tables 生效，其余由 residency_cache_mask 硬置零）
        if float(state.residency_cache_mask.sum().item()) > 0.0:
            state.residency_logits.fill_(0.5 if restart_idx % 2 == 0 else -0.5)
        else:
            state.residency_logits.fill_(-3.0)

        state.parallel_logits.fill_(-4.0)
        w_idx = 0 if cfg.workers <= 0 else 1
        state.parallel_logits[w_idx] = 4.0
    return state


def _make_candidate(
    graph: QueryGraph,
    dplan: DiscretePlan,
    estimator: DiffCardinalityEstimator,
    cost_model: GreyBoxHeteroCostModel,
    cfg: SearchConfig,
    card_cache: dict[tuple[str, ...], float],
    *,
    source: str,
    soft_ms_at_origin: float | None = None,
) -> tuple[CandidatePlan | None, str]:
    """校验离散计划合法性与硬显存边界，返回 (CandidatePlan, reject_reason)。"""
    dplan.pinned_threshold_mib = float(cfg.pinned_threshold_mib)
    dplan.problems = validate_discrete_plan(graph, dplan, limits=cfg.limits, check_device_map=False)
    dplan.legal = len(dplan.problems) == 0
    if not dplan.legal:
        return None, "illegal"
    ev = evaluate_discrete_plan(
        graph,
        dplan,
        estimator,
        cost_model,
        pinned_threshold_mib=cfg.pinned_threshold_mib,
        single_gpu_multipass=cfg.single_gpu_multipass,
        use_residual=cfg.use_residual,
        card_cache=card_cache,
    )
    if not ev["safe"]:
        return None, "memory"
    cand = CandidatePlan(
        plan=dplan,
        total_ms=ev["total_ms"],
        white_ms=ev["white_ms"],
        residual_delta=ev["residual_delta"],
        op_ms=ev["op_ms"],
        xfer_ms=ev["xfer_ms"],
        multipass_ms=ev["multipass_ms"],
        mem_barrier_ms=ev["mem_barrier_ms"],
        peak_vram_mib=ev["peak_vram_mib"],
        root_pred_rows=ev["root_pred_rows"],
        memory_check=ev["discrete_memory_check"],
        source=source,
        signature=plan_signature(dplan),
        soft_ms_at_origin=soft_ms_at_origin,
    )
    return cand, ""


def _filter_neighbor_by_blocks(item: dict[str, Any], active_blocks: frozenset[str]) -> bool:
    blk = item["block"]
    name = item["name"]
    if blk == "parallel_flip":
        return False
    if blk == "device_flip":
        return "device" in active_blocks
    if blk == "residency_flip":
        return "residency" in active_blocks
    if blk == "join_move":
        if name.startswith("swap:"):
            return "direction" in active_blocks
        if name.startswith("algo:"):
            return "algo" in active_blocks
        if name.startswith("idx_nl:"):
            return ("device" in active_blocks) and ("algo" in active_blocks)
        if name.startswith("swap_gpu:"):
            return ("device" in active_blocks) and ("direction" in active_blocks)
        if name.startswith("tree_edge:") or name.startswith("rotate:"):
            return "structure" in active_blocks
    return False


def _fusion_neighbors(dplan: DiscretePlan) -> list[dict[str, Any]]:
    """生成融合开关单步邻域（用于验证 §11.3 第 4 步融合计费与局部精化）。"""
    from .representation import _clone_tree
    out: list[dict[str, Any]] = []
    nodes = list(dplan.root.iter_postorder())
    for idx, node in enumerate(nodes):
        if node.is_leaf or node.device != "gpu" or node.outer is None or node.outer.device != "gpu":
            continue
        root_copy = _clone_tree(dplan.root)
        target = list(root_copy.iter_postorder())[idx]
        target.fused_with_outer = not target.fused_with_outer
        cand = DiscretePlan(
            root=root_copy,
            preagg_device=dplan.preagg_device,
            workers=dplan.workers,
            residency=dict(dplan.residency),
            pinned_threshold_mib=dplan.pinned_threshold_mib,
            tree_edges=dplan.tree_edges,
        )
        out.append({
            "block": "fusion_flip",
            "name": f"fusion:{','.join(target.aliases)}->{int(target.fused_with_outer)}",
            "plan": cand,
        })
    return out


class JointPlanSearcher:
    """阶段 9 核心联合连续梯度搜索器（多起点 + 退火 + 投影 + 离散局部精化）。"""

    def __init__(
        self,
        cost_model: GreyBoxHeteroCostModel,
        estimator: DiffCardinalityEstimator,
        config: SearchConfig | None = None,
    ) -> None:
        self.cost_model = cost_model
        self.estimator = estimator
        self.config = config or SearchConfig()
        self.cost_model.eval()
        self.estimator.eval()

    def search(
        self,
        graph: QueryGraph,
        *,
        init_plan: DiscretePlan | None = None,
        config: SearchConfig | None = None,
        card_cache: dict[tuple[str, ...], float] | None = None,
    ) -> JointSearchOutput:
        cfg = config or self.config
        t_start = time.perf_counter()

        limits_ok, limit_problems, n_trees = check_decode_limits(graph, cfg.limits)
        if not limits_ok:
            raise ValueError(f"查询 {graph.bench}:{graph.query_id} 超出阶段 8 硬上限：{limit_problems}")

        if card_cache is None:
            with torch.no_grad():
                card_cache = self.estimator.predict_all_connected_subsets(graph)
        edge_priors = _compute_edge_priors(graph, card_cache)

        rng = np.random.default_rng(cfg.seed)
        pool: dict[str, CandidatePlan] = {}
        seen_rejected: set[str] = set()
        restarts_summary: list[dict[str, Any]] = []
        candidates_evaluated = 0
        rejected_illegal = 0
        rejected_memory = 0
        relaxed_best_ms = math.inf

        def _record_plan(dplan: DiscretePlan, source: str, soft_ms: float | None = None) -> CandidatePlan | None:
            nonlocal candidates_evaluated, rejected_illegal, rejected_memory
            dplan.pinned_threshold_mib = float(cfg.pinned_threshold_mib)
            sig = plan_signature(dplan)
            if sig in pool:
                existing = pool[sig]
                if soft_ms is not None and (existing.soft_ms_at_origin is None or soft_ms < existing.soft_ms_at_origin):
                    existing.soft_ms_at_origin = soft_ms
                return existing
            if sig in seen_rejected:
                return None
            candidates_evaluated += 1
            cand, rej = _make_candidate(
                graph,
                dplan,
                self.estimator,
                self.cost_model,
                cfg,
                card_cache,
                source=source,
                soft_ms_at_origin=soft_ms,
            )
            if cand is None:
                seen_rejected.add(sig)
                if rej == "illegal":
                    rejected_illegal += 1
                elif rej == "memory":
                    rejected_memory += 1
                return None
            pool[sig] = cand
            return cand

        # 若提供热启动计划（如强解耦或步骤 9.1），先将其本身登记进候选池
        if init_plan is not None:
            _record_plan(init_plan, "init_plan")

        # 1. 多起点退火连续梯度搜索
        t_grad0 = time.perf_counter()
        n_restarts = max(1, cfg.restarts if graph.n > 1 else min(2, cfg.restarts))
        n_steps = max(1, cfg.steps_per_restart if graph.n > 1 else min(20, cfg.steps_per_restart))

        for r_idx in range(n_restarts):
            state = _init_restart_state(graph, edge_priors, r_idx, cfg, rng, init_plan=init_plan)
            opt_params = _apply_active_blocks(state, cfg.active_blocks)
            optimizer = torch.optim.Adam(opt_params, lr=cfg.lr, foreach=False) if opt_params else None

            r_best_soft = math.inf
            r_best_hard = math.inf
            r_last_soft = math.inf

            for step in range(n_steps):
                frac = step / max(1, n_steps - 1)
                # 指数温度退火 tau_start -> tau_end
                tau = cfg.tau_start * ((cfg.tau_end / max(cfg.tau_start, 1e-4)) ** frac)
                use_gumbel = (
                    "structure" in cfg.active_blocks
                    and r_idx >= 2
                    and frac < cfg.gumbel_explore_frac
                    and state.m > max(0, state.n - 1)
                )

                if optimizer is not None:
                    optimizer.zero_grad()

                res_soft = evaluate_continuous_plan(
                    graph,
                    state,
                    self.estimator,
                    self.cost_model,
                    temperature=tau,
                    pinned_threshold_mib=cfg.pinned_threshold_mib,
                    single_gpu_multipass=cfg.single_gpu_multipass,
                    detach_cardinality=False,
                    hard=False,
                    use_residual=cfg.use_residual,
                    limits=cfg.limits,
                    tree_style=cfg.tree_style,
                    sample=use_gumbel,
                    rng=rng if use_gumbel else None,
                    workers_override=cfg.workers,
                )
                soft_ms = float(res_soft["total_ms"].detach().item())
                r_last_soft = soft_ms
                if math.isfinite(soft_ms) and soft_ms < r_best_soft:
                    r_best_soft = soft_ms
                if math.isfinite(soft_ms) and soft_ms < relaxed_best_ms:
                    relaxed_best_ms = soft_ms

                if optimizer is not None and res_soft["total_ms"].requires_grad:
                    loss = torch.log1p(res_soft["total_ms"])
                    loss.backward()
                    # 纯张量 L2 范数裁剪（避免 PyTorch clip_grad_norm_ 默认 foreach=None 触发 torch.distributed 调度）
                    with torch.no_grad():
                        sq_norm = 0.0
                        all_ok = True
                        for p in opt_params:
                            g_p = p.grad
                            if g_p is not None:
                                if not bool(torch.isfinite(g_p).all().item()):
                                    all_ok = False
                                    break
                                sq_norm += float((g_p * g_p).sum().item())
                        if all_ok:
                            total_norm = math.sqrt(sq_norm)
                            if total_norm > 5.0:
                                scale = 5.0 / (total_norm + 1e-6)
                                for p in opt_params:
                                    if p.grad is not None:
                                        p.grad.mul_(scale)
                            optimizer.step()
                            for p in opt_params:
                                p.clamp_(-8.0, 8.0)

                if step % max(1, cfg.eval_hard_every) == 0 or step == n_steps - 1:
                    dplan_step = res_soft["discrete_plan"]
                    cand = _record_plan(dplan_step, f"grad_r{r_idx}_s{step}", soft_ms=soft_ms)
                    if cand is not None and cand.total_ms < r_best_hard:
                        r_best_hard = cand.total_ms

            # 结束该起点：同时解码确定的 bushy 与（可选）left_deep 硬计划
            for style in ((cfg.tree_style, "left_deep") if (cfg.include_left_deep_fallback and cfg.tree_style == "bushy" and graph.n >= 3) else (cfg.tree_style,)):
                sol_end = state.to_solution(temperature=cfg.tau_end, sample=False)
                sol_end = type(sol_end)(
                    adjacency=sol_end.adjacency,
                    device=sol_end.device,
                    algo_gpu=sol_end.algo_gpu,
                    algo_cpu=sol_end.algo_cpu,
                    direction=sol_end.direction,
                    residency=sol_end.residency,
                    parallel=worker_one_hot(cfg.workers),
                    fusion=sol_end.fusion,
                    join_device=sol_end.join_device,
                    join_direction=sol_end.join_direction,
                    join_algo_gpu=sol_end.join_algo_gpu,
                    join_algo_cpu=sol_end.join_algo_cpu,
                    preagg_device=sol_end.preagg_device,
                )
                d_end = decode_binary_plan(
                    graph,
                    sol_end,
                    limits=cfg.limits,
                    tree_style=style,
                    enforce_masks=True,
                    enforce_cache_mask=True,
                    check_device_map=False,
                )
                cand = _record_plan(d_end, f"grad_r{r_idx}_{style}", soft_ms=r_last_soft)
                if cand is not None and cand.total_ms < r_best_hard:
                    r_best_hard = cand.total_ms

            restarts_summary.append({
                "restart": r_idx,
                "best_soft_ms": round(r_best_soft, 3) if math.isfinite(r_best_soft) else None,
                "best_hard_ms": round(r_best_hard, 3) if math.isfinite(r_best_hard) else None,
            })

        gradient_ms = (time.perf_counter() - t_grad0) * 1000.0

        if not pool:
            raise RuntimeError(f"查询 {graph.bench}:{graph.query_id} 未找到任何合法且显存安全的离散计划")

        pre_refine_best = min(pool.values(), key=lambda c: c.total_ms)
        pre_refine_hard_ms = pre_refine_best.total_ms

        # 2. 有界离散局部精化（在全局最优、结构/设备互异次优以及最佳含 GPU 计划上各做坐标下降，防止 w=2 陷入纯 CPU 盆地）
        t_ref0 = time.perf_counter()
        local_refine_steps = 0
        ordered_pool = sorted(pool.values(), key=lambda c: c.total_ms)
        seed_cands: list[CandidatePlan] = []
        seen_seed_tsigs: set[str] = set()
        for c in ordered_pool:
            ts = _target_plan_sig(c.plan)
            if ts not in seen_seed_tsigs:
                seen_seed_tsigs.add(ts)
                seed_cands.append(c)
                if len(seed_cands) >= 2:
                    break
        if "device" in cfg.active_blocks:
            def _has_gpu(dp: DiscretePlan) -> bool:
                return any(nd.device == "gpu" for nd in dp.root.iter_postorder())

            if not any(_has_gpu(c.plan) for c in seed_cands):
                gpu_best = next((c for c in ordered_pool if _has_gpu(c.plan)), None)
                if gpu_best is not None:
                    seed_cands.append(gpu_best)

        for seed_idx, start_cand in enumerate(seed_cands):
            cur = start_cand
            max_steps_here = cfg.local_refine_max_steps if seed_idx == 0 else max(8, cfg.local_refine_max_steps // 3)
            for _ in range(max_steps_here):
                pert = legal_perturbations(
                    graph,
                    cur.plan,
                    limits=cfg.limits,
                    respect_cache_mask=True,
                )
                raw_neighbors = [
                    item for item in pert["neighbors"]
                    if _filter_neighbor_by_blocks(item, cfg.active_blocks)
                ]
                if "fusion" in cfg.active_blocks:
                    raw_neighbors.extend(_fusion_neighbors(cur.plan))

                best_nb: CandidatePlan | None = None
                for item in raw_neighbors:
                    cand_nb = _record_plan(item["plan"], f"refine_{item['name']}")
                    if cand_nb is not None and cand_nb.total_ms < cur.total_ms - 1e-6:
                        if best_nb is None or cand_nb.total_ms < best_nb.total_ms:
                            best_nb = cand_nb
                local_refine_steps += 1
                if best_nb is None:
                    break
                cur = best_nb

        local_refine_ms = (time.perf_counter() - t_ref0) * 1000.0
        total_search_ms = (time.perf_counter() - t_start) * 1000.0

        ranked = sorted(pool.values(), key=lambda c: c.total_ms)
        # 仅对最终保留的 top-k 候选补做完整 device_map 契约校验（搜索内部已通过全部结构/掩码校验）
        verified_ranked = [
            c for c in ranked[: max(12, cfg.top_k_candidates * 3)]
            if len(validate_discrete_plan(graph, c.plan, limits=cfg.limits, check_device_map=True)) == 0
        ]
        if not verified_ranked:
            verified_ranked = ranked[: max(1, cfg.top_k_candidates)]
        top_cands = list(verified_ranked[: max(1, cfg.top_k_candidates)])
        if cfg.include_left_deep_fallback and graph.n >= 3:
            def _is_left_deep(node: JoinTreeNode) -> bool:
                if node.is_leaf:
                    return True
                assert node.outer is not None and node.inner is not None
                return node.inner.is_leaf and _is_left_deep(node.outer)

            if not any(_is_left_deep(c.plan.root) for c in top_cands):
                ld_best = next(
                    (c for c in ranked if _is_left_deep(c.plan.root) and len(validate_discrete_plan(graph, c.plan, limits=cfg.limits, check_device_map=True)) == 0),
                    None,
                )
                if ld_best is not None:
                    if len(top_cands) >= cfg.top_k_candidates:
                        top_cands[-1] = ld_best
                    else:
                        top_cands.append(ld_best)

        best = verified_ranked[0]
        post_refine_hard_ms = best.total_ms
        # 松弛–离散间隙：连续最优相对局部精化前离散解（或最终离散解）的偏差
        ref_soft = best.soft_ms_at_origin if (best.soft_ms_at_origin is not None and math.isfinite(best.soft_ms_at_origin)) else relaxed_best_ms
        relaxation_gap = (ref_soft / max(post_refine_hard_ms, 1e-6)) - 1.0 if math.isfinite(ref_soft) else 0.0
        refine_gain_pct = 100.0 * (pre_refine_hard_ms - post_refine_hard_ms) / max(pre_refine_hard_ms, 1e-6)

        return JointSearchOutput(
            query_id=f"{graph.bench}:{graph.query_id}",
            best=best,
            candidates=top_cands,
            search_ms=round(total_search_ms, 3),
            gradient_ms=round(gradient_ms, 3),
            local_refine_ms=round(local_refine_ms, 3),
            relaxed_best_ms=round(relaxed_best_ms, 4) if math.isfinite(relaxed_best_ms) else post_refine_hard_ms,
            pre_refine_hard_ms=round(pre_refine_hard_ms, 4),
            post_refine_hard_ms=round(post_refine_hard_ms, 4),
            relaxation_gap=round(relaxation_gap, 5),
            local_refine_gain_pct=round(refine_gain_pct, 3),
            candidates_evaluated=candidates_evaluated,
            rejected_illegal=rejected_illegal,
            rejected_memory=rejected_memory,
            local_refine_steps=local_refine_steps,
            limits_ok=limits_ok,
            spanning_trees=n_trees,
            restarts_summary=restarts_summary,
        )


class StrongDecoupledSearcher:
    """§9.3 强解耦主对照：固定设备无关（纯 CPU）连接树结构，仅在其上搜索最优设备放置与融合。"""

    def __init__(
        self,
        cost_model: GreyBoxHeteroCostModel,
        estimator: DiffCardinalityEstimator,
        base_config: SearchConfig | None = None,
    ) -> None:
        self.cost_model = cost_model
        self.estimator = estimator
        self.base_config = base_config or SearchConfig()

    def search(
        self,
        graph: QueryGraph,
        fixed_cpu_plan: DiscretePlan,
        *,
        workers: int | None = None,
        card_cache: dict[tuple[str, ...], float] | None = None,
    ) -> JointSearchOutput:
        w = self.base_config.workers if workers is None else int(workers)
        from .representation import _clone_tree
        init_p = DiscretePlan(
            root=_clone_tree(fixed_cpu_plan.root),
            preagg_device=fixed_cpu_plan.preagg_device,
            workers=w,
            residency={a: "host" for a in graph.relations},
            pinned_threshold_mib=self.base_config.pinned_threshold_mib,
            tree_edges=fixed_cpu_plan.tree_edges,
        )
        # 仅开放设备与融合，严格冻结连接树结构、方向与 CPU 算法
        dec_cfg = SearchConfig(
            restarts=min(4, self.base_config.restarts),
            steps_per_restart=min(40, self.base_config.steps_per_restart),
            lr=self.base_config.lr,
            tau_start=self.base_config.tau_start,
            tau_end=self.base_config.tau_end,
            eval_hard_every=5,
            local_refine_max_steps=self.base_config.local_refine_max_steps,
            top_k_candidates=self.base_config.top_k_candidates,
            workers=w,
            pinned_threshold_mib=self.base_config.pinned_threshold_mib,
            single_gpu_multipass=self.base_config.single_gpu_multipass,
            use_residual=self.base_config.use_residual,
            active_blocks=frozenset({"device", "fusion"}),
            tree_style="bushy",
            include_left_deep_fallback=False,
            seed=self.base_config.seed,
            limits=self.base_config.limits,
        )
        searcher = JointPlanSearcher(self.cost_model, self.estimator, dec_cfg)
        return searcher.search(graph, init_plan=init_p, config=dec_cfg, card_cache=card_cache)


def enumerate_binary_topologies(graph: QueryGraph, max_n: int = 4) -> list[tuple[Any, ...]]:
    """穷举连通小图（n <= max_n）全部无笛卡尔积的有序二叉连接树拓扑。"""
    if graph.n > max_n:
        raise ValueError(f"穷举拓扑仅支持 n <= {max_n}，当前 n={graph.n}")
    if graph.n == 1:
        return [0]

    memo: dict[frozenset[int], list[Any]] = {}

    def _has_edge(s1: frozenset[int], s2: frozenset[int]) -> bool:
        return any(graph.edge_pred(i, j) is not None for i in s1 for j in s2)

    def _gen(nodes: frozenset[int]) -> list[Any]:
        if nodes in memo:
            return memo[nodes]
        if len(nodes) == 1:
            idx = next(iter(nodes))
            memo[nodes] = [idx]
            return memo[nodes]
        res: list[Any] = []
        nlist = sorted(nodes)
        # 枚举非空真子集作为外侧（有序，包含构建/探测交换）
        for r in range(1, len(nlist)):
            for comb in itertools.combinations(nlist, r):
                left = frozenset(comb)
                right = nodes - left
                if not _has_edge(left, right):
                    continue
                ltrees = _gen(left)
                rtrees = _gen(right)
                if not ltrees or not rtrees:
                    continue
                for lt in ltrees:
                    for rt in rtrees:
                        res.append((lt, rt))
        memo[nodes] = res
        return res

    return _gen(frozenset(range(graph.n)))


def _build_discrete_from_topo(
    graph: QueryGraph,
    topo: Any,
    scan_devs: tuple[str, ...],
    join_specs: tuple[tuple[str, str], ...],
    *,
    workers: int,
    preagg_dev: str | None,
    pinned_threshold_mib: float = 0.0,
) -> DiscretePlan:
    j_iter = iter(join_specs)

    def _rec(sub: Any) -> JoinTreeNode:
        if isinstance(sub, int):
            a = graph.relations[sub]
            return JoinTreeNode(aliases=(a,), device=scan_devs[sub], rel_idx=sub, residency="host")
        outer_n = _rec(sub[0])
        inner_n = _rec(sub[1])
        jdev, jalgo = next(j_iter)
        oset = {graph.alias_index(a) for a in outer_n.aliases}
        iset = {graph.alias_index(a) for a in inner_n.aliases}
        preds = tuple(graph.predicates_between(oset, iset))
        return JoinTreeNode(
            aliases=tuple(sorted((*outer_n.aliases, *inner_n.aliases))),
            device=jdev,
            outer=outer_n,
            inner=inner_n,
            algorithm=jalgo,
            predicates=preds,
            join_type="inner",
            fused_with_outer=(jdev == "gpu" and outer_n.device == "gpu"),
        )

    root = _rec(topo)
    dplan = DiscretePlan(
        root=root,
        preagg_device=preagg_dev,
        workers=workers,
        residency={a: "host" for a in graph.relations},
        pinned_threshold_mib=pinned_threshold_mib,
    )
    dplan.problems = validate_discrete_plan(graph, dplan)
    dplan.legal = len(dplan.problems) == 0
    return dplan


class ExhaustiveSubgraphReference:
    """§9.3 / §11.3 小子图穷举参照（n <= 4）：在全合法二叉树 × 设备放置空间寻找精确模型最优。"""

    def __init__(
        self,
        cost_model: GreyBoxHeteroCostModel,
        estimator: DiffCardinalityEstimator,
        *,
        use_residual: bool = True,
    ) -> None:
        self.cost_model = cost_model
        self.estimator = estimator
        self.use_residual = use_residual

    def solve(
        self,
        graph: QueryGraph,
        *,
        workers: int = 0,
        pinned_threshold_mib: float = 0.0,
        max_n: int = 4,
        card_cache: dict[tuple[str, ...], float] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if card_cache is None:
            with torch.no_grad():
                card_cache = self.estimator.predict_all_connected_subsets(graph)
        topos = enumerate_binary_topologies(graph, max_n=max_n)
        scan_choices = [
            ("cpu", "gpu") if graph.can_scan_on_gpu(a) else ("cpu",)
            for a in graph.relations
        ]
        n_joins = max(0, graph.n - 1)
        preagg_choices: tuple[str | None, ...] = (
            (None,)
            if not graph.has_aggregation
            else (("cpu", "gpu") if graph.gpu_preaggregation_allowed else ("cpu",))
        )

        best_cand: CandidatePlan | None = None
        total_checked = 0
        total_legal = 0
        cfg = SearchConfig(workers=workers, pinned_threshold_mib=pinned_threshold_mib, use_residual=self.use_residual)

        join_mode_choices = (("gpu", "hash"), ("cpu", "hash"), ("cpu", "merge"), ("cpu", "nestloop"))
        for topo in topos:
            for sdevs in itertools.product(*scan_choices):
                for jspecs in itertools.product(join_mode_choices, repeat=n_joins):
                    for pdev in preagg_choices:
                        total_checked += 1
                        dp = _build_discrete_from_topo(
                            graph, topo, sdevs, jspecs,
                            workers=workers, preagg_dev=pdev, pinned_threshold_mib=pinned_threshold_mib,
                        )
                        if not dp.legal:
                            continue
                        total_legal += 1
                        cand, _ = _make_candidate(
                            graph, dp, self.estimator, self.cost_model, cfg, card_cache, source="exhaustive",
                        )
                        if cand is not None and (best_cand is None or cand.total_ms < best_cand.total_ms):
                            best_cand = cand

        if best_cand is None:
            raise RuntimeError(f"小子图 {graph.bench}:{graph.query_id} 穷举未找到合法计划")
        return {
            "best": best_cand,
            "topologies": len(topos),
            "checked": total_checked,
            "legal": total_legal,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def build_injection_gucs(
    dplan: DiscretePlan,
    *,
    timeout_s: int = 30,
    extra_gucs: list[str] | None = None,
) -> tuple[list[str], str, dict[str, Any]]:
    """构造阶段 5/8/9 统一的严格注入 GUC 列表与规范化目标字典。"""
    tp = dplan.to_target_plan()
    dm, norm = target_device_map(tp, exact_join_order=True, hard_prune=True)
    gucs = [
        "SET jit = off",
        "SET pg_strom.enabled = on",
        "SET pg_strom.cpu_fallback = off",
        "SET pg_strom.cost_adapter = off",
        "SET pg_strom.card_estimates = ''",
        f"SET max_parallel_workers_per_gather = {int(dplan.workers)}",
        "SET pg_strom.device_map_exact_join_order = on",
        "SET pg_strom.device_map_hard_prune = on",
        f"SET pg_strom.device_map = '{dm}'",
        f"SET statement_timeout = '{int(timeout_s)}s'",
    ]
    if dplan.pinned_threshold_mib > 0.0:
        gucs.append(f"SET pg_strom.pinned_inner_buffer_threshold = '{int(round(dplan.pinned_threshold_mib))}MB'")
    else:
        gucs.append("SET pg_strom.pinned_inner_buffer_threshold = 0")
    if dplan.workers > 0:
        gucs += [
            "SET parallel_setup_cost = 0",
            "SET parallel_tuple_cost = 0",
            "SET min_parallel_table_scan_size = 0",
            "SET min_parallel_index_scan_size = 0",
            f"SET pg_strom.device_map_workers = {int(dplan.workers)}",
        ]
    if extra_gucs:
        gucs.extend(extra_gucs)
    return gucs, dm, norm


def build_native_fallback_gucs(
    workers: int,
    hw_path: str | Path,
    card_str: str,
    *,
    timeout_s: int = 30,
    pinned_threshold_mib: float = 0.0,
) -> list[str]:
    """确定性回退至同代价模型、同基数估计器的原生规划器（阶段 8 model_{w}_estcard）。"""
    gucs = [
        "SET jit = off",
        "SET pg_strom.enabled = on",
        "SET pg_strom.cpu_fallback = off",
        "SET pg_strom.device_map = ''",
        "SET pg_strom.device_map_exact_join_order = off",
        "SET pg_strom.device_map_hard_prune = off",
        f"SET max_parallel_workers_per_gather = {int(workers)}",
        "SET pg_strom.cost_adapter = model",
        f"SET pg_strom.cost_model_config = '{Path(hw_path).resolve()}'",
        f"SET pg_strom.card_estimates = '{card_str}'",
        f"SET statement_timeout = '{int(timeout_s)}s'",
    ]
    if pinned_threshold_mib > 0.0:
        gucs.append(f"SET pg_strom.pinned_inner_buffer_threshold = '{int(round(pinned_threshold_mib))}MB'")
    else:
        gucs.append("SET pg_strom.pinned_inner_buffer_threshold = 0")
    return gucs


class PlanInjector:
    """阶段 9.6 安全注入引擎：预检 EXPLAIN -> 实机执行 -> 结果摘要校验 -> 确定性原生回退。"""

    def __init__(
        self,
        env: Env,
        hw_path: str | Path,
        *,
        timeout_s: int = 30,
    ) -> None:
        self.env = env
        self.hw_path = Path(hw_path)
        self.timeout_s = int(timeout_s)

    def preflight_candidates(
        self,
        bench: str,
        sql: str,
        candidates: list[CandidatePlan],
        *,
        extra_gucs: list[str] | None = None,
    ) -> dict[str, Any]:
        """按模型代价顺序对 top-k 候选执行轻量 EXPLAIN（非 ANALYZE）预检，选出首个完全匹配的计划。"""
        t0 = time.perf_counter()
        attempts: list[dict[str, Any]] = []
        selected: CandidatePlan | None = None
        selected_gucs: list[str] | None = None
        selected_norm: dict[str, Any] | None = None
        selected_dm: str | None = None
        selected_plan_doc: dict[str, Any] | None = None

        from .db import explain_json

        for idx, cand in enumerate(candidates):
            gucs, dm, norm = build_injection_gucs(cand.plan, timeout_s=self.timeout_s, extra_gucs=extra_gucs)
            try:
                doc, res = explain_json(self.env, bench, sql, gucs, analyze=False)
                root_p = doc["Plan"] if "Plan" in doc else doc
                obs = logical_plan(root_p, partition_scan_aliases(res.err))
                summ = summarize(root_p, obs)
                mm = placement_mismatches(norm, obs, summ, planned=True)
                ok = (res.rc == 0 and len(mm) == 0)
                attempts.append({
                    "rank": idx,
                    "source": cand.source,
                    "model_ms": round(cand.total_ms, 3),
                    "rc": res.rc,
                    "ok": ok,
                    "mismatches": mm,
                    "planning_ms": doc.get("Planning Time"),
                })
                if ok:
                    selected = cand
                    selected_gucs = gucs
                    selected_norm = norm
                    selected_dm = dm
                    selected_plan_doc = doc
                    break
            except Exception as exc:  # noqa: BLE001
                attempts.append({
                    "rank": idx,
                    "source": cand.source,
                    "model_ms": round(cand.total_ms, 3),
                    "rc": -1,
                    "ok": False,
                    "error": str(exc).splitlines()[0][:240],
                })

        preflight_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": selected is not None,
            "selected": selected,
            "gucs": selected_gucs,
            "device_map": selected_dm,
            "normalized_target": selected_norm,
            "preflight_plan": selected_plan_doc,
            "preflight_ms": round(preflight_ms, 3),
            "attempts": attempts,
        }

    def execute_once(
        self,
        bench: str,
        sql: str,
        preflight: dict[str, Any],
        *,
        fallback_workers: int = 0,
        fallback_card_str: str = "",
        pinned_threshold_mib: float = 0.0,
        allow_fallback: bool = True,
    ) -> dict[str, Any]:
        """执行预检通过的注入计划；若预检失败或实机报错/超时则按契约确定性回退至同估计器原生规划器。"""
        from .db import explain_json

        if preflight["ok"]:
            try:
                doc, res = explain_json(self.env, bench, sql, preflight["gucs"], analyze=True)
                root_p = doc["Plan"] if "Plan" in doc else doc
                obs = logical_plan(root_p, partition_scan_aliases(res.err))
                summ = summarize(root_p, obs)
                mm_actual = placement_mismatches(preflight["normalized_target"], obs, summ, planned=False)
                short_circuit_only = bool(mm_actual) and all("没有执行次数" in m for m in mm_actual)
                return {
                    "status": "ok",
                    "fallback_used": False,
                    "fallback_reason": None,
                    "planning_ms": float(doc.get("Planning Time", 0.0)),
                    "execution_ms": float(doc.get("Execution Time", 0.0)),
                    "plan_sha256": summ["plan_sha256"],
                    "actual_mismatches": mm_actual,
                    "planned_match": True,
                    "placement_match": len(mm_actual) == 0,
                    "short_circuit_only": short_circuit_only,
                    "gpu_used": int(summ.get("gpu_nodes", 0)) > 0,
                    "gpu_nodes": int(summ.get("gpu_nodes", 0)),
                    "gpu_executed_nodes": int(summ.get("gpu_executed_nodes", 0)),
                    "workers_launched": int(summ.get("workers_launched", 0)),
                    "fusion_groups": fusion_map(root_p),
                    "gucs_used": preflight["gucs"],
                    "explain_doc": doc,
                }
            except Exception as exc:  # noqa: BLE001
                err_msg = str(exc).splitlines()[0][:300]
                if not allow_fallback:
                    return {
                        "status": "error",
                        "fallback_used": False,
                        "fallback_reason": err_msg,
                        "error": err_msg,
                    }
                fb_reason = f"exec_error:{err_msg}"
        else:
            if not allow_fallback:
                return {
                    "status": "preflight_failed",
                    "fallback_used": False,
                    "fallback_reason": "preflight_failed",
                    "error": "preflight_failed",
                }
            fb_reason = "preflight_failed"

        # 确定性回退至阶段 8 同代价模型、同基数估计器原生规划器
        fb_gucs = build_native_fallback_gucs(
            fallback_workers,
            self.hw_path,
            fallback_card_str,
            timeout_s=self.timeout_s,
            pinned_threshold_mib=pinned_threshold_mib,
        )
        try:
            doc, res = explain_json(self.env, bench, sql, fb_gucs, analyze=True)
            root_p = doc["Plan"] if "Plan" in doc else doc
            obs = logical_plan(root_p, partition_scan_aliases(res.err))
            summ = summarize(root_p, obs)
            return {
                "status": "ok",
                "fallback_used": True,
                "fallback_reason": fb_reason,
                "planning_ms": float(doc.get("Planning Time", 0.0)),
                "execution_ms": float(doc.get("Execution Time", 0.0)),
                "plan_sha256": summ["plan_sha256"],
                "actual_mismatches": [],
                "planned_match": False,
                "placement_match": False,
                "short_circuit_only": False,
                "gpu_used": int(summ.get("gpu_nodes", 0)) > 0,
                "gpu_nodes": int(summ.get("gpu_nodes", 0)),
                "gpu_executed_nodes": int(summ.get("gpu_executed_nodes", 0)),
                "workers_launched": int(summ.get("workers_launched", 0)),
                "fusion_groups": fusion_map(root_p),
                "gucs_used": fb_gucs,
                "explain_doc": doc,
            }
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc).splitlines()[0][:300]
            return {
                "status": "error",
                "fallback_used": True,
                "fallback_reason": f"{fb_reason} -> fallback_error:{err_msg}",
                "error": err_msg,
            }

    def verify_digest(
        self,
        bench: str,
        sql: str,
        gucs: list[str],
        ref_digest: tuple[int, int] | None,
    ) -> dict[str, Any]:
        from .db import result_digest

        nrows, dig, _ = result_digest(self.env, bench, sql, gucs)
        return {
            "n": int(nrows),
            "hash": int(dig),
            "digest_match": bool(ref_digest is not None and (int(nrows), int(dig)) == ref_digest),
        }


def choose_parallel_by_stage7_rule(
    res_w0: JointSearchOutput,
    res_w2: JointSearchOutput,
    *,
    theta: float = 0.0,
) -> tuple[int, JointSearchOutput]:
    """沿用阶段 7 冻结的灰盒并行度决策规则（dev 标定 theta*=0.00）：仅预测增益超阈值才选 w=2。"""
    c0 = res_w0.best.total_ms
    c2 = res_w2.best.total_ms
    gain = (c0 - c2) / max(c0, 1e-6)
    if gain > theta:
        return 2, res_w2
    return 0, res_w0
