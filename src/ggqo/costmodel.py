# -*- coding: utf-8 -*-
"""阶段 6：面向 PostgreSQL + PG-Strom 的可微灰盒异构代价模型。

遵循 docs/代价模型方案.md（修订版）：
- 物理白盒主干（五大可微积木 + 四段 GPU 计费 + 完整物理算子族）由本机微基准配置
  configs/hardware_config.json 动态加载，基准单位统一为 Byte、ms、MiB；
- 限幅轻量残差 MLP（14 -> 32 -> 1，513 参数，0.3 * tanh 限幅）末层零初始化，
  输入经对数压缩与开发集冻结标准化；
- 提供 evaluate_soft（连续求导）与 evaluate_hard（纯 0/1 硬计划复核与精确显存校验）
  双入口，以及阶段 7 宿主四段适配接口 gpu_cost_segments；
- 保留既有顶层函数与常数兼容层，确保 search.py 与既有回归测试平稳运行。
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .plan import device as plan_device
from .plan import provider as plan_provider

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_HARDWARE_CONFIG = ROOT / "configs" / "hardware_config.json"
DEFAULT_CATALOG_STATS = ROOT / "configs" / "catalog_stats.json"

TUPLE_HEADER_BYTES = 24.0
PLAN_FEAT_DIM = 14
MODEL_VERSION = "stage6-greybox-2026-12-01"

_BYTES_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(B|KB|MB|GB|KiB|MiB|GiB)\b")
_GPU_JOIN_QUAL_RE = re.compile(r"GPU .*Join Quals \[([1-9][0-9]*)\]")


def load_hardware_config(path: Path | str | None = None) -> dict[str, Any]:
    """动态加载硬件标定配置，不把机器参数写死在模型代码中。"""
    cfg_path = Path(path) if path is not None else DEFAULT_HARDWARE_CONFIG
    if not cfg_path.exists():
        raise FileNotFoundError(f"找不到硬件标定配置文件：{cfg_path}")
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def load_catalog_stats(path: Path | str | None = None) -> dict[str, dict[str, dict[str, Any]]]:
    """加载静态系统目录（pg_class）表行数与表字节统计。"""
    stats_path = Path(path) if path is not None else DEFAULT_CATALOG_STATS
    if not stats_path.exists():
        return {}
    doc = json.loads(stats_path.read_text(encoding="utf-8"))
    return doc.get("databases", {})


def _parse_size_bytes(text: str | None) -> float | None:
    if not text or not isinstance(text, str):
        return None
    m = _BYTES_RE.search(text.strip())
    if not m:
        return None
    val = float(m.group(1))
    scale = {
        "B": 1.0,
        "KB": 1024.0, "KiB": 1024.0,
        "MB": 1024.0 ** 2, "MiB": 1024.0 ** 2,
        "GB": 1024.0 ** 3, "GiB": 1024.0 ** 3,
    }[m.group(2)]
    return val * scale


def pg_parallel_divisor(workers: float) -> float:
    """PostgreSQL 规划器 get_parallel_divisor 近似公式（用于将每进程 Plan Rows 还原为总行数）。"""
    w = max(0.0, float(workers))
    if w <= 0.0:
        return 1.0
    if w < 3.0:
        return w + max(0.1, 1.0 - 0.3 * w)
    return w + 0.1


def _to_tensor(value: Any, ref: torch.Tensor | None = None) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        if ref is not None and (value.device != ref.device or value.dtype != ref.dtype):
            return value.to(device=ref.device, dtype=ref.dtype)
        return value
    dtype = ref.dtype if ref is not None else torch.float32
    dev = ref.device if ref is not None else torch.device("cpu")
    return torch.tensor(float(value), dtype=dtype, device=dev)


# ---------------------------------------------------------------------------
# PostgreSQL EXPLAIN 计划树 -> 统一中间表示（Plan IR）
# ---------------------------------------------------------------------------

def extract_plan_ir(
    explain_plan: dict[str, Any],
    *,
    bench: str | None = None,
    card_source: str = "plan",
    gucs: dict[str, Any] | None = None,
    catalog_stats: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """将 PostgreSQL / PG-Strom EXPLAIN JSON 解析为可供白盒求值与求导的计划树表示。

    card_source:
      - "plan": 严格使用原生规划估计 Plan Rows / Plan Width 与静态系统目录 reltuples（默认部署口径）
      - "actual": 诊断模式，使用 EXPLAIN ANALYZE 的 Actual Rows / Actual Loops 分离物理误差与基数误差
    """
    if card_source not in ("plan", "actual"):
        raise ValueError(f"card_source 须为 'plan' 或 'actual'，收到：{card_source}")
    if catalog_stats is None:
        catalog_stats = load_catalog_stats()
    db_tables = catalog_stats.get(bench or "", {})
    gucs = gucs or {}

    pinned_thresh_raw = gucs.get("pg_strom.pinned_inner_buffer_threshold")
    pinned_threshold_mib = 0.0
    if pinned_thresh_raw is not None:
        parsed = _parse_size_bytes(str(pinned_thresh_raw))
        if parsed is not None:
            pinned_threshold_mib = parsed / (1024.0 ** 2)
        else:
            try:
                pinned_threshold_mib = max(0.0, float(pinned_thresh_raw))
            except ValueError:
                pinned_threshold_mib = 0.0

    single_gpu_mp = str(gucs.get("pg_strom.enable_single_gpu_pinned_multipass", "off")).lower() in (
        "on", "true", "1",
    )

    ops: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    max_workers = 0

    def _lookup_rel(relation: str | None, schema: str | None) -> dict[str, Any] | None:
        if not relation:
            return None
        if schema and schema != "public":
            hit = db_tables.get(f"{schema}.{relation}")
            if hit:
                return hit
        return db_tables.get(relation)

    def _is_parameterized_index(node: dict[str, Any]) -> bool:
        ntype = node.get("Node Type") or ""
        if ntype not in ("Index Scan", "Index Only Scan", "Bitmap Heap Scan"):
            return False
        for key in ("Index Cond", "Filter", "Recheck Cond"):
            cond = str(node.get(key) or "")
            if "." in cond or "Param" in cond:
                return True
        # 嵌套循环内侧的 Index Scan 若无显式表前缀，通常仍由外侧键驱动
        return ntype in ("Index Scan", "Index Only Scan")

    def _visit(
        node: dict[str, Any],
        node_id: str,
        active_workers: int,
        loop_multiplier: float,
        under_parallel: bool,
        is_nl_inner: bool = False,
    ) -> int:
        nonlocal max_workers
        ntype = str(node.get("Node Type") or "")
        prov = plan_provider(node)
        dev = plan_device(node)
        q_init = 1.0 if dev == "gpu" else 0.0
        rel = node.get("Relation Name")
        schema = node.get("Schema")
        pa = bool(node.get("Parallel Aware"))

        # 确定当前子树并行工作进程数
        if card_source == "actual":
            node_w = int(node.get("Workers Launched") or node.get("Workers Planned") or 0)
        else:
            node_w = int(node.get("Workers Planned") or 0)
        if ntype in ("Gather", "Gather Merge"):
            child_workers = max(node_w, 0)
            max_workers = max(max_workers, child_workers)
            child_under_parallel = child_workers > 0
        else:
            child_workers = active_workers
            child_under_parallel = under_parallel

        children_raw = node.get("Plans") or []
        data_children = [
            (idx, c) for idx, c in enumerate(children_raw)
            if c.get("Parent Relationship") not in ("InitPlan", "SubPlan")
        ]

        # 先访问子节点，以便获知子流是否真正处于并行分片（pa=True 向上传播）
        nl_inner_mode = None
        child_indices: list[int] = []
        if ntype == "Nested Loop" and len(data_children) == 2:
            outer_idx_raw, outer_raw = data_children[0]
            inner_idx_raw, inner_raw = data_children[1]
            outer_op_idx = _visit(
                outer_raw, f"{node_id}.{outer_idx_raw}",
                child_workers, loop_multiplier, child_under_parallel, is_nl_inner=False,
            )
            outer_op = ops[outer_op_idx]
            outer_out_rows = max(0.0, outer_op["out_rows"] * outer_op["loops"])

            inner_type = str(inner_raw.get("Node Type") or "")
            if inner_type == "Materialize":
                nl_inner_mode = "materialized"
                inner_loop_mult = 1.0
            elif inner_type == "Memoize":
                nl_inner_mode = "memoized"
                inner_loop_mult = 1.0
            elif _is_parameterized_index(inner_raw):
                nl_inner_mode = "indexed_cpu"
                inner_loop_mult = max(1.0, outer_out_rows)
            else:
                nl_inner_mode = "unindexed_rescan"
                inner_loop_mult = max(1.0, outer_out_rows)

            inner_op_idx = _visit(
                inner_raw, f"{node_id}.{inner_idx_raw}",
                child_workers, inner_loop_mult, child_under_parallel, is_nl_inner=True,
            )
            child_indices = [outer_op_idx, inner_op_idx]
        else:
            child_is_nl_in = is_nl_inner and ntype in ("Materialize", "Memoize")
            for idx, c in data_children:
                c_idx = _visit(
                    c, f"{node_id}.{idx}",
                    child_workers,
                    1.0 if ntype in ("Materialize", "Memoize") else loop_multiplier,
                    child_under_parallel,
                    is_nl_inner=child_is_nl_in,
                )
                child_indices.append(c_idx)

        # 判断当前节点是否属于并行分片数据流（非并行复制维表不乘并行除数）
        is_parallel_stream = under_parallel and ntype not in ("Gather", "Gather Merge") and (
            pa or any(ops[ci]["is_parallel_stream"] for ci in child_indices)
        )

        # 节点自身规划/真实行数与行宽
        plan_rows = max(0.0, float(node.get("Plan Rows") or 0.0))
        plan_width = max(0.0, float(node.get("Plan Width") or 0.0))
        actual_rows = max(0.0, float(node.get("Actual Rows") or 0.0))
        actual_loops = int(node.get("Actual Loops") or 0)

        p_div = pg_parallel_divisor(active_workers) if is_parallel_stream else 1.0
        n_procs = max(1, active_workers + 1) if is_parallel_stream else 1

        # Materialize / Memoize / Nested Loop 内侧节点的 Plan Rows 与 Actual Rows 本身就是单轮每循环行数
        is_per_loop_inner = is_nl_inner or ntype in ("Materialize", "Memoize")
        if card_source == "plan":
            est_rows_per_loop = plan_rows if is_per_loop_inner else (plan_rows * p_div)
            est_loops = max(1.0, loop_multiplier)
            executed = True
        else:
            executed = actual_loops > 0
            if not executed:
                est_rows_per_loop = 0.0
                est_loops = 0.0
            elif is_per_loop_inner:
                est_rows_per_loop = actual_rows
                est_loops = 1.0 if ntype in ("Materialize", "Memoize") else float(actual_loops)
            elif is_parallel_stream:
                # 并行分片流中实际总行数 = actual_rows * actual_loops，归到全查询口径
                est_loops = max(1.0, loop_multiplier)
                est_rows_per_loop = (actual_rows * actual_loops) / est_loops
            elif under_parallel and ntype not in ("Gather", "Gather Merge"):
                # 并行子树内的非并行复制扫描（每个进程独立扫描一份相同维表）
                est_rows_per_loop = actual_rows
                est_loops = 1.0
            else:
                est_loops = float(actual_loops)
                est_rows_per_loop = actual_rows

        # 确定算子类别、基表全扫描行数、连接深度、显存工作集与缓存标志
        rel_stat = _lookup_rel(rel, schema)
        cat_rows = float(rel_stat["reltuples"]) if rel_stat else 0.0
        cat_avg_w = float(rel_stat["avg_row_bytes"]) if rel_stat else 0.0

        join_depths = sorted(
            int(m.group(1))
            for k in node
            if (m := _GPU_JOIN_QUAL_RE.fullmatch(k))
        )
        cpu_outer = bool(node.get("CPU Outer Input") is True)
        gpu_buf_bytes = _parse_size_bytes(node.get("GpuJoin buffer usage"))
        gpu_cache_hit = 1.0 if any(
            k.startswith("GPU-Cache Counters") and bool(node.get(k))
            for k in node
        ) else 0.0

        # 确定扫描全表输入行数与有效行宽（区分基表过滤前扫描量 vs 过滤后输出量）
        has_filter = bool(node.get("Filter") or node.get("GPU Scan Quals"))
        if prov in ("GpuScan", "GpuJoin", "GpuPreAgg"):
            if prov == "GpuScan":
                kind = "gpu_scan"
            elif prov == "GpuJoin":
                kind = "gpu_join"
            else:
                kind = "gpu_preagg"
            # GPU 外侧基表扫描行数：优先用静态目录（或诊断模式下用 GPU Scan Counters 的 Source Rows）
            if cpu_outer and child_indices:
                scan_rows = ops[child_indices[-1]]["out_rows"]
                scan_width = ops[child_indices[-1]]["out_width"]
            else:
                src_rows_actual = float((node.get("GPU Scan Counters") or {}).get("Source Rows") or 0.0)
                if card_source == "actual" and src_rows_actual > 0.0:
                    scan_rows = src_rows_actual
                elif cat_rows > 0.0:
                    scan_rows = max(cat_rows, est_rows_per_loop)
                else:
                    scan_rows = est_rows_per_loop
                scan_width = max(plan_width, cat_avg_w * 0.25 if has_filter else plan_width)
        elif ntype == "Seq Scan":
            kind = "cpu_scan"
            scan_rows = max(cat_rows, est_rows_per_loop) if cat_rows > 0.0 else est_rows_per_loop
            scan_width = max(plan_width, cat_avg_w * 0.25 if has_filter else plan_width)
        elif ntype in ("Index Scan", "Index Only Scan", "Bitmap Heap Scan"):
            kind = "cpu_index_scan"
            scan_rows = est_rows_per_loop
            scan_width = plan_width
        elif ntype == "Hash Join":
            kind = "cpu_hash_join"
            scan_rows = 0.0
            scan_width = plan_width
        elif ntype == "Hash":
            kind = "cpu_hash_build"
            scan_rows = 0.0
            scan_width = plan_width
        elif ntype == "Nested Loop":
            kind = "cpu_nested_loop"
            scan_rows = 0.0
            scan_width = plan_width
        elif ntype == "Merge Join":
            kind = "cpu_merge_join"
            scan_rows = 0.0
            scan_width = plan_width
        elif ntype in ("Aggregate", "Group", "Unique"):
            kind = "cpu_agg"
            scan_rows = 0.0
            scan_width = plan_width
        elif ntype in ("Sort", "Incremental Sort"):
            kind = "cpu_sort"
            scan_rows = 0.0
            scan_width = plan_width
        elif ntype in ("Gather", "Gather Merge"):
            kind = "cpu_gather"
            scan_rows = 0.0
            scan_width = plan_width
        elif ntype == "Materialize":
            kind = "cpu_materialize"
            scan_rows = 0.0
            scan_width = plan_width
        elif ntype == "Memoize":
            kind = "cpu_memoize"
            scan_rows = 0.0
            scan_width = plan_width
        elif ntype in ("Limit", "Append", "Merge Append", "Result", "Subquery Scan", "Bitmap Index Scan"):
            kind = "passthrough"
            scan_rows = 0.0
            scan_width = plan_width
        else:
            kind = "passthrough"
            scan_rows = 0.0
            scan_width = plan_width

        # 估计 GPU 节点构建缓冲字节（若 EXPLAIN 无 GpuJoin buffer usage，用内侧子计划行宽估）
        inner_child_indices = (
            child_indices[:-1] if (prov in ("GpuJoin", "GpuPreAgg") and cpu_outer and child_indices)
            else child_indices
        )
        if prov in ("GpuJoin", "GpuPreAgg") and inner_child_indices:
            est_build_bytes = sum(
                ops[ci]["out_rows"] * (ops[ci]["out_width"] + TUPLE_HEADER_BYTES) * 1.4
                for ci in inner_child_indices
            )
            if card_source == "actual" and gpu_buf_bytes is not None:
                build_bytes = gpu_buf_bytes
            else:
                build_bytes = est_build_bytes
        else:
            build_bytes = 0.0

        op_idx = len(ops)
        ops.append({
            "idx": op_idx,
            "node_id": node_id,
            "kind": kind,
            "node_type": ntype,
            "provider": prov,
            "device": dev,
            "q_init": q_init,
            "relation": rel,
            "parallel_aware": pa,
            "is_parallel_stream": is_parallel_stream,
            "workers": child_workers if ntype in ("Gather", "Gather Merge") else (active_workers if is_parallel_stream else 0),
            "under_parallel": under_parallel,
            "scan_rows": scan_rows,
            "table_rows": max(cat_rows, est_rows_per_loop),
            "scan_width": scan_width,
            "out_rows": est_rows_per_loop,
            "out_width": plan_width,
            "loops": est_loops,
            "executed": executed,
            "children": child_indices,
            "inner_children": inner_child_indices,
            "cpu_outer": cpu_outer,
            "join_depth": len(join_depths),
            "build_bytes": build_bytes,
            "cache_hit": gpu_cache_hit,
            "nl_inner_mode": nl_inner_mode,
            "memoize_hit_ratio": 0.5,
            "agg_strategy": str(node.get("Strategy") or "Plain"),
            "is_bitmap_scan": ntype == "Bitmap Heap Scan",
            "has_filter": has_filter,
        })

        for c_idx in child_indices:
            c_op = ops[c_idx]
            # 同一 GPU 物理节点内部融合已展开在单节点内；跨物理节点边默认未融合（f_init=0）
            edges.append({
                "src": c_idx,
                "dst": op_idx,
                "edge_rows": c_op["out_rows"],
                "edge_bytes": c_op["out_rows"] * (c_op["out_width"] + TUPLE_HEADER_BYTES),
                "f_init": 0.0,
                "residency_src": c_op["cache_hit"],
                "is_cpu_outer_to_gpu": bool(cpu_outer and c_idx == child_indices[-1]),
            })
        return op_idx

    root_idx = _visit(explain_plan, "0", 0, 1.0, False)
    return {
        "schema": "ggqo.plan-ir.v1",
        "bench": bench,
        "card_source": card_source,
        "root_idx": root_idx,
        "max_workers": max_workers,
        "pinned_threshold_mib": pinned_threshold_mib,
        "single_gpu_multipass": single_gpu_mp,
        "ops": ops,
        "edges": edges,
    }


# ---------------------------------------------------------------------------
# 可微灰盒异构代价模型（PyTorch nn.Module）
# ---------------------------------------------------------------------------

class GreyBoxHeteroCostModel(nn.Module):
    """基于物理白盒主干与限幅轻量残差 MLP 的可微异构代价模型。"""

    def __init__(
        self,
        hw_cfg: dict[str, Any] | Path | str | None = None,
        *,
        plan_feat_dim: int = PLAN_FEAT_DIM,
        use_residual: bool = False,
        residual_bound: float = 0.3,
    ) -> None:
        super().__init__()
        if hw_cfg is None or isinstance(hw_cfg, (str, Path)):
            self.hw = load_hardware_config(hw_cfg)
        else:
            self.hw = hw_cfg
        self.plan_feat_dim = int(plan_feat_dim)
        self.use_residual = bool(use_residual)
        self.residual_bound = float(residual_bound)

        # 冻结特征标准化统计量（由开发集拟合后写入 buffer，不随梯度更新）
        self.register_buffer("feat_mean", torch.zeros(self.plan_feat_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(self.plan_feat_dim, dtype=torch.float32))

        # 2 层极轻量化残差 MLP：14 -> 32 -> 1（513 个可训练参数），末层严格零初始化
        self.residual_mlp = nn.Sequential(
            nn.Linear(self.plan_feat_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.residual_mlp[-1].weight)
        nn.init.zeros_(self.residual_mlp[-1].bias)

    def set_feature_norm(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        with torch.no_grad():
            self.feat_mean.copy_(mean.to(device=self.feat_mean.device, dtype=self.feat_mean.dtype))
            self.feat_std.copy_(std.clamp(min=1e-6).to(device=self.feat_std.device, dtype=self.feat_std.dtype))

    # --- 基础光滑数学原语（借鉴 Felix 代数光滑核，量纲一致无指数溢出）---

    @staticmethod
    def smooth_max(
        a: torch.Tensor, b: torch.Tensor, *, eps_rel: float = 1e-5, eps_abs: float = 1e-6,
    ) -> torch.Tensor:
        eps = eps_rel * (a.abs() + b.abs()) + eps_abs
        return 0.5 * (a + b + torch.sqrt((a - b) ** 2 + eps ** 2))

    @staticmethod
    def smooth_switch(q_u: torch.Tensor, q_v: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
        """归零归一化代数切换函数：q_u == q_v 时精确为 0，|q_u - q_v| == 1 时精确为 1。"""
        root_eps = math.sqrt(eps)
        denom = math.sqrt(1.0 + eps) - root_eps
        return (torch.sqrt((q_u - q_v) ** 2 + eps) - root_eps) / denom

    def cpu_speedup(self, workers: torch.Tensor | float, ref: torch.Tensor | None = None) -> torch.Tensor:
        w = _to_tensor(workers, ref).clamp(min=0.0)
        par = self.hw["parallel"]
        return 1.0 + par["par_A"] * (1.0 - torch.exp(-par["par_b"] * w))

    # --- 积木 1：四段 GPU 计费与完整单算子隔离耗时 ---

    def kds_d2h_final_ms(
        self,
        out_rows: torch.Tensor | float,
        out_bytes: torch.Tensor | float,
        workers: torch.Tensor | float = 0.0,
    ) -> torch.Tensor:
        r = _to_tensor(out_rows).clamp(min=0.0)
        b = _to_tensor(out_bytes, r).clamp(min=0.0)
        pcie = self.hw["pcie"]
        scan = self.hw["scan"]
        speedup = self.cpu_speedup(workers, r)
        d2h_wire = b / pcie["d2h_b_per_ms"]
        unpack = (r * scan["kds_d2h_ms_per_row"] + b * scan["kds_d2h_ms_per_byte"]) / speedup
        return d2h_wire + unpack

    def gpu_cost_segments(
        self,
        op_kind: str,
        *,
        input_rows: torch.Tensor | float,
        input_width: torch.Tensor | float = 24.0,
        inner_bytes: torch.Tensor | float = 0.0,
        probe_bytes: torch.Tensor | float = 0.0,
        output_rows: torch.Tensor | float = 0.0,
        output_width: torch.Tensor | float = 24.0,
        workers: torch.Tensor | float = 0.0,
        cache_hit: torch.Tensor | float = 0.0,
        to_cpu: torch.Tensor | float = 1.0,
        fused_into_parent: torch.Tensor | float = 0.0,
        fused_with_child: torch.Tensor | float = 0.0,
        managed_mode: bool = False,
    ) -> dict[str, torch.Tensor]:
        """按阶段 5/7 宿主补丁 pgstrom_apply_cost_adapter 的四段契约返回 ms 与 PG 代价单位。

        映射关系（与 README.md / pg-strom-6.2-device-map.patch 严格一致）：
          - scan / preagg: startup_cost = startup, total_cost = startup + run + final
          - join:          startup_cost = startup + inner, total_cost = startup + inner + run + final
        """
        r_in = _to_tensor(input_rows).clamp(min=0.0)
        w_in = _to_tensor(input_width, r_in).clamp(min=0.0)
        b_in = r_in * (w_in + TUPLE_HEADER_BYTES)
        b_inner = _to_tensor(inner_bytes, r_in).clamp(min=0.0)
        b_probe = _to_tensor(probe_bytes, r_in).clamp(min=0.0)
        r_out = _to_tensor(output_rows, r_in).clamp(min=0.0)
        w_out = _to_tensor(output_width, r_in).clamp(min=0.0)
        b_out = r_out * (w_out + TUPLE_HEADER_BYTES)
        w_par = _to_tensor(workers, r_in).clamp(min=0.0)
        c_hit = _to_tensor(cache_hit, r_in).clamp(min=0.0, max=1.0)
        leave_gpu = _to_tensor(to_cpu, r_in).clamp(min=0.0, max=1.0)
        f_up = _to_tensor(fused_into_parent, r_in).clamp(min=0.0, max=1.0)
        f_dn = _to_tensor(fused_with_child, r_in).clamp(min=0.0, max=1.0)

        scan = self.hw["scan"]
        join = self.hw["join"]
        ops_cfg = self.hw["operators"]
        mem_cfg = self.hw["memory"]
        cache_scale = 1.0 - c_hit * (1.0 - scan["cache_factor"])

        startup = torch.zeros_like(r_in)
        inner = torch.zeros_like(r_in)
        run = torch.zeros_like(r_in)

        if op_kind == "scan":
            startup = (1.0 - f_dn) * (scan["gpu_scan_startup_ms"] + w_par * ops_cfg["gpu_worker_setup_ms"])
            run = cache_scale * self.smooth_max(
                b_in / scan["gpu_bw_b_per_ms"], r_in * scan["gpu_ms_per_row"],
            )
        elif op_kind == "join":
            startup = (1.0 - f_dn) * (join["gpu_join_startup_ms"] + w_par * ops_cfg["gpu_worker_setup_ms"])
            build_rate = mem_cfg["managed_ms_per_b"] if managed_mode else join["gpu_join_build_ms_per_b"]
            inner = b_inner * build_rate
            run = b_probe * join["gpu_join_probe_ms_per_b"] + b_out * join["gpu_mat_ms_per_b"]
        elif op_kind == "preagg":
            startup = (1.0 - f_dn) * (scan["gpu_scan_startup_ms"] + w_par * ops_cfg["gpu_worker_setup_ms"])
            run = r_in * ops_cfg["gpu_preagg_ms_per_row"] + r_out * ops_cfg["gpu_preagg_ms_per_group"]
        else:
            raise ValueError(f"未知 GPU 算子类型：{op_kind}")

        final = leave_gpu * (1.0 - f_up) * self.kds_d2h_final_ms(r_out, b_out, w_par)
        pub_startup = startup + inner if op_kind == "join" else startup
        total = pub_startup + run + final
        ms_per_cost = self.hw["pg_unit"]["ms_per_cost"]
        return {
            "startup_ms": startup,
            "inner_ms": inner,
            "run_ms": run,
            "final_ms": final,
            "public_startup_ms": pub_startup,
            "total_ms": total,
            "public_startup_pg": pub_startup / ms_per_cost,
            "total_pg": total / ms_per_cost,
        }

    def op_scan_ms(
        self,
        rows: torch.Tensor | float,
        row_width: torch.Tensor | float,
        q: torch.Tensor | float,
        *,
        workers: torch.Tensor | float = 0.0,
        cache_hit: torch.Tensor | float = 0.0,
        out_rows: torch.Tensor | float | None = None,
        out_width: torch.Tensor | float | None = None,
        to_cpu: torch.Tensor | float = 0.0,
        is_index: bool = False,
        loops: torch.Tensor | float = 1.0,
    ) -> torch.Tensor:
        r = _to_tensor(rows).clamp(min=0.0)
        w = _to_tensor(row_width, r).clamp(min=0.0)
        q_t = _to_tensor(q, r).clamp(min=0.0, max=1.0)
        w_par = _to_tensor(workers, r).clamp(min=0.0)
        c_hit = _to_tensor(cache_hit, r).clamp(min=0.0, max=1.0)
        lp = _to_tensor(loops, r).clamp(min=0.0)

        scan = self.hw["scan"]
        bytes_total = r * (w + TUPLE_HEADER_BYTES)
        cache_scale = 1.0 - c_hit * (1.0 - scan["cache_factor"])
        speedup = self.cpu_speedup(w_par, r)

        if is_index:
            idx_row_rate = max(scan["idx_row_ms"], scan["cpu_ms_per_row"])
            t_cpu = lp * (scan["idx_probe_ms"] + r * idx_row_rate) / speedup
        else:
            cpu_work = self.smooth_max(
                bytes_total / scan["cpu_bw_b_per_ms"], r * scan["cpu_ms_per_row"],
            ) * cache_scale
            t_cpu = lp * (scan["cpu_scan_startup_ms"] + cpu_work / speedup)

        r_out = r if out_rows is None else _to_tensor(out_rows, r).clamp(min=0.0)
        w_out = w if out_width is None else _to_tensor(out_width, r).clamp(min=0.0)
        seg = self.gpu_cost_segments(
            "scan",
            input_rows=r,
            input_width=w,
            output_rows=r_out,
            output_width=w_out,
            workers=w_par,
            cache_hit=c_hit,
            to_cpu=to_cpu,
        )
        t_gpu = lp * seg["total_ms"]
        return (1.0 - q_t) * t_cpu + q_t * t_gpu

    def op_join_ms(
        self,
        build_bytes: torch.Tensor | float,
        probe_bytes: torch.Tensor | float,
        out_bytes: torch.Tensor | float,
        q: torch.Tensor | float,
        *,
        workers: torch.Tensor | float = 0.0,
        out_rows: torch.Tensor | float = 0.0,
        to_cpu: torch.Tensor | float = 0.0,
        fused_with_child: torch.Tensor | float = 0.0,
        managed_mode: bool = False,
    ) -> torch.Tensor:
        bb = _to_tensor(build_bytes).clamp(min=0.0)
        pb = _to_tensor(probe_bytes, bb).clamp(min=0.0)
        ob = _to_tensor(out_bytes, bb).clamp(min=0.0)
        q_t = _to_tensor(q, bb).clamp(min=0.0, max=1.0)
        w_par = _to_tensor(workers, bb).clamp(min=0.0)
        r_out = _to_tensor(out_rows, bb).clamp(min=0.0)

        join = self.hw["join"]
        speedup = self.cpu_speedup(w_par, bb)
        # CPU 连接：纯 CPU 构建 + 探测 + 物化，排除 GPU 启动与 PCIe 传输
        cpu_work = (
            bb * join["cpu_join_build_ms_per_b"]
            + pb * join["cpu_join_probe_ms_per_b"]
            + ob * join["cpu_mat_ms_per_b"]
        )
        t_cpu = join["cpu_join_startup_ms"] + cpu_work / speedup

        out_w = ob / r_out.clamp(min=1.0) - TUPLE_HEADER_BYTES
        seg = self.gpu_cost_segments(
            "join",
            input_rows=torch.zeros_like(bb),
            inner_bytes=bb,
            probe_bytes=pb,
            output_rows=r_out,
            output_width=out_w.clamp(min=0.0),
            workers=w_par,
            to_cpu=to_cpu,
            fused_with_child=fused_with_child,
            managed_mode=managed_mode,
        )
        return (1.0 - q_t) * t_cpu + q_t * seg["total_ms"]

    def op_nested_loop_ms(
        self,
        outer_rows: torch.Tensor | float,
        inner_rows: torch.Tensor | float,
        inner_bytes: torch.Tensor | float,
        q_inner: torch.Tensor | float = 0.0,
        *,
        workers: torch.Tensor | float = 0.0,
        is_indexed_cpu: bool = False,
        indexed_match_rows: torch.Tensor | float | None = None,
        inner_once_ms: torch.Tensor | float = 0.0,
        memoize_distinct_ratio: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """嵌套循环耗时：分离参数化索引探查（O(r_outer * r_match)）与物化全表重扫（O(r_outer * r_inner)）。"""
        r_out = _to_tensor(outer_rows).clamp(min=0.0)
        r_in = _to_tensor(inner_rows, r_out).clamp(min=0.0)
        b_in = _to_tensor(inner_bytes, r_out).clamp(min=0.0)
        q_t = _to_tensor(q_inner, r_out).clamp(min=0.0, max=1.0)
        w_par = _to_tensor(workers, r_out).clamp(min=0.0)
        t_once = _to_tensor(inner_once_ms, r_out).clamp(min=0.0)

        scan = self.hw["scan"]
        join = self.hw["join"]
        speedup = self.cpu_speedup(w_par, r_out)

        # 物化重扫分支（Materialize(GpuScan / Seq Scan)）
        mat_cost = t_once + (
            b_in * join["mat_write_ms_per_b"]
            + r_out * r_in * (join["mat_read_ms_per_row"] + join["nl_qual_ms_per_pair"])
        ) / speedup

        r_match = r_in if indexed_match_rows is None else _to_tensor(indexed_match_rows, r_out).clamp(min=0.0)

        if memoize_distinct_ratio is not None:
            eta = _to_tensor(memoize_distinct_ratio, r_out).clamp(min=1e-4, max=1.0)
            miss_probes = r_out * eta
            hit_probes = r_out * (1.0 - eta)
            idx_row_rate = max(scan["idx_row_ms"], scan["cpu_ms_per_row"])
            return (
                miss_probes * (scan["idx_probe_ms"] + r_match * idx_row_rate)
                + hit_probes * join["mat_read_ms_per_row"]
            ) / speedup

        if is_indexed_cpu:
            idx_row_rate = max(scan["idx_row_ms"], scan["cpu_ms_per_row"])
            idx_cost = r_out * (scan["idx_probe_ms"] + r_match * idx_row_rate) / speedup
            # 当 q_inner 从 0（CPU 参数化索引探查）滑向 1（GPU 无索引物化扫描），平滑插值呈现二次方正梯度
            return (1.0 - q_t) * idx_cost + q_t * mat_cost

        return mat_cost

    def op_merge_join_ms(
        self,
        left_bytes: torch.Tensor | float,
        right_bytes: torch.Tensor | float,
        out_bytes: torch.Tensor | float,
        *,
        workers: torch.Tensor | float = 0.0,
    ) -> torch.Tensor:
        lb = _to_tensor(left_bytes).clamp(min=0.0)
        rb = _to_tensor(right_bytes, lb).clamp(min=0.0)
        ob = _to_tensor(out_bytes, lb).clamp(min=0.0)
        speedup = self.cpu_speedup(workers, lb)
        return (lb + rb + ob) * self.hw["join"]["cpu_merge_ms_per_b"] / speedup

    def op_agg_ms(
        self,
        in_rows: torch.Tensor | float,
        out_groups: torch.Tensor | float,
        out_width: torch.Tensor | float,
        q: torch.Tensor | float,
        *,
        workers: torch.Tensor | float = 0.0,
        to_cpu: torch.Tensor | float = 0.0,
        fused_with_child: torch.Tensor | float = 0.0,
        agg_strategy: str = "Hashed",
    ) -> torch.Tensor:
        r_in = _to_tensor(in_rows).clamp(min=0.0)
        r_g = _to_tensor(out_groups, r_in).clamp(min=0.0)
        w_out = _to_tensor(out_width, r_in).clamp(min=0.0)
        q_t = _to_tensor(q, r_in).clamp(min=0.0, max=1.0)
        w_par = _to_tensor(workers, r_in).clamp(min=0.0)
        ops_cfg = self.hw["operators"]
        speedup = self.cpu_speedup(w_par, r_in)

        # 仅 Hashed 策略建立分组哈希表，Sorted/Plain 流式聚合无哈希表每组构建开销
        if agg_strategy == "Hashed":
            t_cpu = (
                r_in * ops_cfg["cpu_agg_ms_per_row"] + r_g * ops_cfg["cpu_agg_ms_per_group"]
            ) / speedup
        else:
            t_cpu = (r_in * ops_cfg["cpu_agg_ms_per_row"] * 0.4) / speedup
        seg = self.gpu_cost_segments(
            "preagg",
            input_rows=r_in,
            output_rows=r_g,
            output_width=w_out,
            workers=w_par,
            to_cpu=to_cpu,
            fused_with_child=fused_with_child,
        )
        return (1.0 - q_t) * t_cpu + q_t * seg["total_ms"]

    def op_sort_ms(
        self,
        rows: torch.Tensor | float,
        row_width: torch.Tensor | float,
        *,
        workers: torch.Tensor | float = 0.0,
    ) -> torch.Tensor:
        r = _to_tensor(rows).clamp(min=0.0)
        w = _to_tensor(row_width, r).clamp(min=0.0)
        b = r * (w + TUPLE_HEADER_BYTES)
        ops_cfg = self.hw["operators"]
        speedup = self.cpu_speedup(workers, r)
        t_comp = r * torch.log1p(r) * ops_cfg["cpu_sort_ms_per_rlogr"]
        t_mem = b * ops_cfg["cpu_sort_ms_per_b"]
        return self.smooth_max(t_comp, t_mem) / speedup

    def op_gather_ms(
        self,
        out_rows: torch.Tensor | float,
        out_width: torch.Tensor | float,
        *,
        workers: torch.Tensor | float = 0.0,
    ) -> torch.Tensor:
        r = _to_tensor(out_rows).clamp(min=0.0)
        w = _to_tensor(out_width, r).clamp(min=0.0)
        w_par = _to_tensor(workers, r).clamp(min=0.0)
        ops_cfg = self.hw["operators"]
        has_w = w_par / (w_par + 1e-4)
        b = r * (w + TUPLE_HEADER_BYTES)
        return has_w * (
            ops_cfg["gather_startup_ms"]
            + w_par * ops_cfg["gpu_worker_setup_ms"]
            + b * ops_cfg["gather_ms_per_b"]
        )

    # --- 积木 2 & 3：跨设备 PCIe 传输、KDS 解包与算子融合折减 ---

    def edge_transfer_ms(
        self,
        edge_bytes: torch.Tensor | float,
        edge_rows: torch.Tensor | float,
        q_u: torch.Tensor | float,
        q_v: torch.Tensor | float,
        f_uv: torch.Tensor | float = 0.0,
        *,
        workers: torch.Tensor | float = 0.0,
        residency_u: torch.Tensor | float = 0.0,
        include_kds_unpack: bool = True,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """跨设备边传输与边界解包耗时：同设备精确为 0，融合生效时按 (1 - f_eff) 折减。"""
        b = _to_tensor(edge_bytes).clamp(min=0.0)
        r = _to_tensor(edge_rows, b).clamp(min=0.0)
        qu = _to_tensor(q_u, b).clamp(min=0.0, max=1.0)
        qv = _to_tensor(q_v, b).clamp(min=0.0, max=1.0)
        f = _to_tensor(f_uv, b).clamp(min=0.0, max=1.0)
        res_u = _to_tensor(residency_u, b).clamp(min=0.0, max=1.0)

        pcie = self.hw["pcie"]
        zero_t = torch.zeros_like(qu)
        # C1 方向分离切换：q_v > q_u 仅触发 H2D，q_u > q_v 仅触发 D2H，q_u == q_v 时两端精确为 0 且零方向串扰
        sw_h2d = self.smooth_switch(zero_t, F.relu(qv - qu), eps=eps)
        sw_d2h = self.smooth_switch(zero_t, F.relu(qu - qv), eps=eps)
        f_eff = f * qu * qv

        t_h2d = (b / pcie["h2d_b_per_ms"] + pcie["dma_startup_ms"]) * (1.0 - res_u)
        if include_kds_unpack:
            t_d2h = pcie["dma_startup_ms"] + self.kds_d2h_final_ms(r, b, workers)
        else:
            t_d2h = b / pcie["d2h_b_per_ms"] + pcie["dma_startup_ms"]

        return (sw_h2d * t_h2d + sw_d2h * t_d2h) * (1.0 - f_eff)

    # --- 积木 4：路径相关峰值显存、Pinned 多趟阶梯与托管内存软屏障 ---

    def peak_vram_mib(
        self,
        timeline_mibs: torch.Tensor,
        *,
        hard: bool = False,
        tau_mib: float | None = None,
    ) -> torch.Tensor:
        if timeline_mibs.numel() == 0:
            return torch.tensor(self.hw["memory"]["base_mib"], dtype=timeline_mibs.dtype, device=timeline_mibs.device)
        if hard or timeline_mibs.numel() == 1:
            return timeline_mibs.max(dim=-1).values
        tau = float(tau_mib if tau_mib is not None else self.hw["memory"]["tau_mem_mib"])
        return tau * torch.logsumexp(timeline_mibs / tau, dim=-1)

    def pinned_multipass_ms(
        self,
        build_mibs: torch.Tensor | float,
        outer_ms: torch.Tensor | float,
        q_join: torch.Tensor | float,
        *,
        pinned_threshold_mib: float = 0.0,
        partition_mib: float | None = None,
        n_gpus: int | None = None,
    ) -> torch.Tensor:
        """Pinned 开启时的多趟平滑阶梯代理（关闭时精确返回 0）。"""
        m = _to_tensor(build_mibs).clamp(min=0.0)
        t_out = _to_tensor(outer_ms, m).clamp(min=0.0)
        q = _to_tensor(q_join, m).clamp(min=0.0, max=1.0)
        if pinned_threshold_mib <= 0.0:
            return torch.zeros_like(m)

        p_cfg = self.hw["memory"]["pinned"]
        part = max(
            float(partition_mib if partition_mib is not None else p_cfg["min_partition_mib"]),
            float(p_cfg["min_partition_mib"]),
        )
        ng = max(1, int(n_gpus if n_gpus is not None else p_cfg["n_gpus"]))
        m_eff = part * ng
        tau = float(p_cfg["tau_step_mib"])
        max_j = int(p_cfg["max_passes_J"])

        trigger = torch.sigmoid((m - float(pinned_threshold_mib)) / max(1.0, 0.25 * float(pinned_threshold_mib)))
        extra_passes = torch.zeros_like(m)
        for j in range(1, max_j + 1):
            extra_passes = extra_passes + torch.sigmoid((m - j * m_eff) / tau)

        # 计入阶段 4/5 实测的主机到显存分区装载时间
        staging_h2d_ms = (
            (m * (1024.0 ** 2)) / self.hw["pcie"]["h2d_b_per_ms"]
            * float(p_cfg["staging_h2d_overhead_factor"])
        )
        return q * trigger * extra_passes * (t_out + staging_h2d_ms)

    def mem_barrier_ms(
        self, peak_mib: torch.Tensor | float, *, conformal: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """C1 连续二次显存软惩罚（未越界精确为 0），以及可选共形几何屏障系数。"""
        pm = _to_tensor(peak_mib)
        mem = self.hw["memory"]
        excess = F.relu(pm - float(mem["vram_cap_mib"]))
        penalty = float(mem["lambda_oom"]) * (excess ** 2)
        if conformal:
            ratio = pm / float(mem["vram_hard_mib"])
            alpha = 1.0 / (1.0 - ratio).clamp(min=0.05)
        else:
            alpha = torch.ones_like(pm)
        return penalty, alpha

    def verify_discrete_memory(
        self,
        timeline_mibs: list[float],
        gpu_join_build_bytes: list[float],
        *,
        pinned_threshold_mib: float = 0.0,
        partition_mib: float | None = None,
        single_gpu_multipass: bool = False,
    ) -> dict[str, Any]:
        """纯 0/1 离散硬计划精确显存与精确 ceil 分区校验。"""
        mem = self.hw["memory"]
        p_cfg = mem["pinned"]
        exact_peak = max(timeline_mibs) if timeline_mibs else float(mem["base_mib"])
        vram_ok = exact_peak <= float(mem["vram_hard_mib"])
        n_gpus = int(p_cfg["n_gpus"])
        part_mib = max(
            float(partition_mib if partition_mib is not None else p_cfg["min_partition_mib"]),
            float(p_cfg["min_partition_mib"]),
        )
        max_parts = (
            int(p_cfg["max_partitions_single_gpu_multipass"])
            if single_gpu_multipass
            else int(p_cfg["max_partitions_default"])
        )
        reasons: list[str] = []
        if not vram_ok:
            reasons.append(f"精确峰值显存 {exact_peak:.1f} MiB 超过上限 {mem['vram_hard_mib']:.1f} MiB")

        pinned_details = []
        for idx, b_bytes in enumerate(gpu_join_build_bytes):
            mib = max(0.0, float(b_bytes)) / (1024.0 ** 2)
            if pinned_threshold_mib > 0.0 and mib >= pinned_threshold_mib:
                div = max(1, math.ceil(mib / part_mib))
                rescans = math.ceil(div / max(1, n_gpus))
                supported = div <= max_parts
                if not supported:
                    reasons.append(f"连接 #{idx} Pinned 分区数 {div} 超过当前上限 {max_parts}")
                pinned_details.append({
                    "join_idx": idx,
                    "build_mib": round(mib, 2),
                    "triggered": True,
                    "partitions": div,
                    "rescans": rescans,
                    "supported": supported,
                })
            else:
                pinned_details.append({
                    "join_idx": idx,
                    "build_mib": round(mib, 2),
                    "triggered": False,
                    "partitions": 0,
                    "rescans": 1,
                    "supported": True,
                })

        return {
            "safe": vram_ok and all(d["supported"] for d in pinned_details),
            "exact_peak_mib": round(exact_peak, 2),
            "vram_hard_mib": float(mem["vram_hard_mib"]),
            "vram_ok": vram_ok,
            "pinned_details": pinned_details,
            "reasons": reasons,
        }

    # --- 积木 5：重叠区间并发干扰倍率与阻尼不动点求解器 ---

    def concurrency_multiplier(
        self,
        rho_gpu: torch.Tensor | float,
        rho_cpu: torch.Tensor | float,
        q: torch.Tensor | float,
    ) -> torch.Tensor:
        """C1 连续二次分段并发干扰倍率：单任务无重叠时精确等于 1.0。"""
        rg = _to_tensor(rho_gpu).clamp(min=0.0)
        rc = _to_tensor(rho_cpu, rg).clamp(min=0.0)
        qt = _to_tensor(q, rg).clamp(min=0.0, max=1.0)
        c = self.hw["concurrency"]
        gpu_pen = float(c["alpha_gpu"]) * (F.relu(rg - float(c["rho_knee_gpu"])) ** 2)
        cpu_pen = float(c["alpha_cpu"]) * (F.relu(rc - float(c["rho_knee_cpu"])) ** 2)
        return 1.0 + qt * gpu_pen + (1.0 - qt) * cpu_pen

    def solve_concurrency_fixed_point(
        self,
        isolated_ms: torch.Tensor,
        gpu_loads: torch.Tensor,
        cpu_loads: torch.Tensor,
        q_vec: torch.Tensor,
        *,
        start_offsets_ms: torch.Tensor | None = None,
        max_iter: int | None = None,
        damping: float | None = None,
        tol: float | None = None,
        differentiable: bool = True,
    ) -> dict[str, Any]:
        """按重叠时间窗执行阻尼不动点迭代，固定停止条件、迭代上限与不收敛回退。"""
        c = self.hw["concurrency"]
        n = isolated_ms.shape[0]
        starts = (
            torch.zeros_like(isolated_ms)
            if start_offsets_ms is None
            else start_offsets_ms.to(device=isolated_ms.device, dtype=isolated_ms.dtype)
        )
        if n <= 1:
            mult = self.concurrency_multiplier(gpu_loads, cpu_loads, q_vec)
            adj = isolated_ms * mult
            makespan = (starts + adj).max() if n == 1 else torch.zeros((), dtype=isolated_ms.dtype, device=isolated_ms.device)
            return {
                "adjusted_ms": adj,
                "multipliers": mult,
                "rho_gpu": gpu_loads,
                "rho_cpu": cpu_loads,
                "makespan_ms": makespan,
                "iterations": 0,
                "converged": True,
                "fallback_used": False,
            }

        eta = float(damping if damping is not None else c["fixed_point_damping"])
        eps_tol = float(tol if tol is not None else c["fixed_point_tol"])
        iters_cap = int(
            max_iter if max_iter is not None
            else (c["fixed_point_max_iter_diff"] if differentiable else c["fixed_point_max_iter_offline"])
        )

        eye = torch.eye(n, dtype=isolated_ms.dtype, device=isolated_ms.device)

        def _overlap_loads(dur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            ends = starts + dur
            ov_start = torch.maximum(starts.unsqueeze(1), starts.unsqueeze(0))
            ov_end = torch.minimum(ends.unsqueeze(1), ends.unsqueeze(0))
            ov = F.relu(ov_end - ov_start)
            frac_other = (ov / dur.clamp(min=1e-4).unsqueeze(1)) * (1.0 - eye)
            return gpu_loads + frac_other @ gpu_loads, cpu_loads + frac_other @ cpu_loads

        # 以隔离时间窗重叠作为初值，使同构并发组可在 1 轮内收敛、异构并发组快速稳定
        rho_g, rho_c = _overlap_loads(isolated_ms)
        prev_g, prev_c = rho_g, rho_c
        converged = False
        iters_done = 0

        for step in range(1, max(1, iters_cap) + 1):
            iters_done = step
            mult = self.concurrency_multiplier(rho_g, rho_c, q_vec)
            dur = isolated_ms * mult
            hat_g, hat_c = _overlap_loads(dur)

            next_g = (1.0 - eta) * rho_g + eta * hat_g
            next_c = (1.0 - eta) * rho_c + eta * hat_c

            delta = max(
                float((next_g - rho_g).abs().max().detach().item()),
                float((next_c - rho_c).abs().max().detach().item()),
            )
            prev_g, prev_c = rho_g, rho_c
            rho_g, rho_c = next_g, next_c
            if delta < eps_tol:
                converged = True
                break

        fallback_used = False
        if not converged:
            # 确定性不收敛回退：取最近两轮的保守上界，避免振荡低估
            fallback_used = True
            rho_g = torch.maximum(rho_g, prev_g)
            rho_c = torch.maximum(rho_c, prev_c)

        final_mult = self.concurrency_multiplier(rho_g, rho_c, q_vec)
        final_adj = isolated_ms * final_mult
        final_ends = starts + final_adj
        if differentiable:
            makespan = final_ends[0]
            for idx in range(1, n):
                makespan = self.smooth_max(makespan, final_ends[idx])
        else:
            makespan = final_ends.max()

        return {
            "adjusted_ms": final_adj,
            "multipliers": final_mult,
            "rho_gpu": rho_g,
            "rho_cpu": rho_c,
            "makespan_ms": makespan,
            "iterations": iters_done,
            "converged": converged,
            "fallback_used": fallback_used,
        }

    # --- 整棵执行计划树求值（支持连续求导 evaluate_soft 与纯 0/1 硬复核 evaluate_hard）---

    def evaluate_plan_ir(
        self,
        plan_ir: dict[str, Any],
        *,
        q_override: torch.Tensor | None = None,
        f_override: torch.Tensor | None = None,
        workers_override: torch.Tensor | float | None = None,
        pinned_threshold_mib: float | None = None,
        single_gpu_multipass: bool | None = None,
        concurrency_gpu_load: torch.Tensor | float = 1.0,
        concurrency_cpu_load: torch.Tensor | float = 0.0,
        hard: bool = False,
        conformal: bool = False,
    ) -> dict[str, Any]:
        ops = plan_ir["ops"]
        edges = plan_ir["edges"]
        ref_dev = self.feat_mean.device
        ref_dtype = self.feat_mean.dtype
        zero = torch.zeros((), dtype=ref_dtype, device=ref_dev)

        if q_override is not None:
            q_vec = q_override.to(device=ref_dev, dtype=ref_dtype).clamp(0.0, 1.0)
        else:
            q_vec = torch.tensor([op["q_init"] for op in ops], dtype=ref_dtype, device=ref_dev)
        if hard:
            q_vec = (q_vec >= 0.5).to(dtype=ref_dtype)

        if f_override is not None:
            f_vec = f_override.to(device=ref_dev, dtype=ref_dtype).clamp(0.0, 1.0)
        else:
            f_vec = torch.tensor([e["f_init"] for e in edges], dtype=ref_dtype, device=ref_dev)
        if hard:
            f_vec = (f_vec >= 0.5).to(dtype=ref_dtype)

        pin_thresh = (
            float(pinned_threshold_mib)
            if pinned_threshold_mib is not None
            else float(plan_ir.get("pinned_threshold_mib", 0.0))
        )
        sg_mp = (
            bool(single_gpu_multipass)
            if single_gpu_multipass is not None
            else bool(plan_ir.get("single_gpu_multipass", False))
        )

        # 建立父节点映射以判断哪些算子属于 Nested Loop 内侧、哪些 GPU 算子直出给 CPU
        parent_of: dict[int, int] = {}
        for e in edges:
            parent_of[e["src"]] = e["dst"]

        # 标记由上层 Nested Loop 统一计价的 Materialize/Memoize/参数化索引子节点，避免重复计费
        nl_owned_inner: set[int] = set()
        for op in ops:
            if op["kind"] == "cpu_nested_loop" and len(op["children"]) == 2:
                mode = op.get("nl_inner_mode")
                if mode in ("materialized", "memoized", "indexed_cpu"):
                    nl_owned_inner.add(op["children"][1])

        op_costs: list[torch.Tensor] = [zero for _ in ops]
        op_vram_mibs: list[torch.Tensor] = [zero for _ in ops]
        multipass_total = zero
        gpu_join_build_bytes_hard: list[float] = []

        # 计划级汇总统计量（用于 14 维对数压缩残差特征）
        tot_scan_bytes = zero
        tot_build_bytes = zero
        tot_probe_bytes = zero
        tot_d2h_bytes = zero
        tot_nl_pairs = zero
        max_loops_t = torch.ones((), dtype=ref_dtype, device=ref_dev)
        sum_width = zero
        n_width = 0

        mem_cfg = self.hw["memory"]
        chunk_mib = float(mem_cfg["chunk_buffer_mib"])
        mib_per_grp = float(mem_cfg["mib_per_group"])

        # 自底向上遍历（ops 按后序追加，子节点索引严格小于父节点）
        for op in ops:
            i = op["idx"]
            if not op["executed"]:
                continue
            q_i = q_vec[i]
            w_i = (
                _to_tensor(workers_override, zero)
                if workers_override is not None
                else _to_tensor(op["workers"], zero)
            )
            kind = op["kind"]
            r_out = _to_tensor(op["out_rows"], zero)
            w_out = _to_tensor(op["out_width"], zero)
            lp = _to_tensor(op["loops"], zero)
            max_loops_t = self.smooth_max(max_loops_t, lp)
            if op["out_width"] > 0:
                sum_width = sum_width + w_out
                n_width += 1

            # 若为 NL 已统一计价的 Materialize / Memoize / 参数化索引内表，仅保留单次子计划成本供 NL 吸收
            if i in nl_owned_inner:
                if kind == "cpu_materialize":
                    op_costs[i] = zero
                elif kind == "cpu_memoize":
                    op_costs[i] = zero
                elif kind == "cpu_index_scan":
                    op_costs[i] = zero
                continue

            if kind in ("cpu_scan", "gpu_scan"):
                r_scan = _to_tensor(op["scan_rows"], zero)
                w_scan = _to_tensor(op["scan_width"], zero)
                tot_scan_bytes = tot_scan_bytes + lp * r_scan * (w_scan + TUPLE_HEADER_BYTES)
                # 跨设备回传解包交由积木 2（边模块）统一计费，单节点不重复计 final
                cost_i = self.op_scan_ms(
                    r_scan, w_scan, q_i,
                    workers=w_par if (w_par := w_i) is not None else 0.0,
                    cache_hit=op["cache_hit"],
                    out_rows=r_out,
                    out_width=w_out,
                    to_cpu=0.0,
                    is_index=False,
                    loops=lp,
                )
                op_costs[i] = cost_i
                op_vram_mibs[i] = q_i * chunk_mib

            elif kind == "cpu_index_scan":
                r_scan = _to_tensor(op["scan_rows"], zero)
                w_scan = _to_tensor(op["scan_width"], zero)
                tot_scan_bytes = tot_scan_bytes + lp * r_scan * (w_scan + TUPLE_HEADER_BYTES)
                op_costs[i] = self.op_scan_ms(
                    r_scan, w_scan, q_i,
                    workers=w_i, out_rows=r_out, out_width=w_out,
                    to_cpu=0.0, is_index=True, loops=lp,
                )

            elif kind == "cpu_hash_build":
                # 由父 Hash Join 合并计算构建成本，避免重复
                op_costs[i] = zero

            elif kind == "cpu_hash_join":
                b_bytes = zero
                p_bytes = zero
                for ci in op["children"]:
                    cop = ops[ci]
                    cb = _to_tensor(cop["out_rows"] * (cop["out_width"] + TUPLE_HEADER_BYTES), zero)
                    if cop["kind"] == "cpu_hash_build":
                        b_bytes = b_bytes + cb
                    else:
                        p_bytes = p_bytes + cb
                o_bytes = r_out * (w_out + TUPLE_HEADER_BYTES)
                tot_build_bytes = tot_build_bytes + lp * b_bytes
                tot_probe_bytes = tot_probe_bytes + lp * p_bytes
                op_costs[i] = lp * self.op_join_ms(
                    b_bytes, p_bytes, o_bytes, q_i, workers=w_i, out_rows=r_out, to_cpu=0.0,
                )

            elif kind in ("gpu_join", "gpu_preagg"):
                # PG-Strom 多深度融合流水线单元：1 次启动 + 外侧基表扫描（若非 cpu_outer）+ 各层连接构建/探测 + 可选预聚合
                outer_scan_ms = zero
                if not op["cpu_outer"] and op["scan_rows"] > 0:
                    r_scan = _to_tensor(op["scan_rows"], zero)
                    w_scan = _to_tensor(op["scan_width"], zero)
                    tot_scan_bytes = tot_scan_bytes + lp * r_scan * (w_scan + TUPLE_HEADER_BYTES)
                    seg_scan = self.gpu_cost_segments(
                        "scan", input_rows=r_scan, input_width=w_scan,
                        output_rows=r_out, output_width=w_out,
                        workers=w_i, cache_hit=op["cache_hit"], to_cpu=0.0,
                    )
                    outer_scan_ms = seg_scan["run_ms"] + seg_scan["startup_ms"]
                else:
                    outer_scan_ms = _to_tensor(
                        self.hw["join"]["gpu_join_startup_ms"], zero,
                    ) + w_i * self.hw["operators"]["gpu_worker_setup_ms"]

                b_bytes = _to_tensor(op["build_bytes"], zero)
                depth_factor = max(1, int(op["join_depth"])) if kind == "gpu_join" or op["join_depth"] > 0 else 0
                p_rows = _to_tensor(op["scan_rows"] if not op["cpu_outer"] else (
                    ops[op["children"][-1]]["out_rows"] if op["children"] else 0.0
                ), zero)
                p_bytes = p_rows * (_to_tensor(op["scan_width"], zero) + TUPLE_HEADER_BYTES) * max(1, depth_factor)
                o_bytes = r_out * (w_out + TUPLE_HEADER_BYTES)

                join_part = zero
                if depth_factor > 0:
                    tot_build_bytes = tot_build_bytes + lp * b_bytes
                    tot_probe_bytes = tot_probe_bytes + lp * p_bytes
                    # 当 Pinned 关闭且构建较大时自动按 managed_mode 计价
                    use_managed = pin_thresh <= 0.0 and float(op["build_bytes"]) >= 256.0 * (1024.0 ** 2)
                    seg_j = self.gpu_cost_segments(
                        "join",
                        input_rows=p_rows,
                        inner_bytes=b_bytes,
                        probe_bytes=p_bytes,
                        output_rows=r_out,
                        output_width=w_out,
                        workers=w_i,
                        to_cpu=0.0,
                        fused_with_child=1.0,  # 融合组共享一次外侧启动
                        managed_mode=use_managed,
                    )
                    join_part = seg_j["inner_ms"] + seg_j["run_ms"]

                    # Pinned 多趟惩罚
                    b_mib = b_bytes / (1024.0 ** 2)
                    multipass_total = multipass_total + self.pinned_multipass_ms(
                        b_mib, outer_scan_ms, q_i, pinned_threshold_mib=pin_thresh,
                    )
                    if float(q_i.detach().item()) >= 0.5:
                        gpu_join_build_bytes_hard.append(float(op["build_bytes"]))

                preagg_part = zero
                agg_vram_mib = zero
                if kind == "gpu_preagg":
                    seg_a = self.gpu_cost_segments(
                        "preagg",
                        input_rows=p_rows,
                        output_rows=r_out,
                        output_width=w_out,
                        workers=w_i,
                        to_cpu=0.0,
                        fused_with_child=1.0,
                    )
                    preagg_part = seg_a["run_ms"]
                    agg_vram_mib = r_out * mib_per_grp

                gpu_unit_ms = outer_scan_ms + join_part + preagg_part
                # 若连续搜索把该单元滑向 CPU，平滑混合等效 CPU 耗时
                cpu_equiv = zero
                if op["scan_rows"] > 0 and not op["cpu_outer"]:
                    cpu_equiv = cpu_equiv + self.op_scan_ms(
                        op["scan_rows"], op["scan_width"], 0.0, workers=w_i, loops=1.0,
                    )
                if depth_factor > 0:
                    cpu_equiv = cpu_equiv + self.op_join_ms(b_bytes, p_bytes, o_bytes, 0.0, workers=w_i)
                if kind == "gpu_preagg":
                    cpu_equiv = cpu_equiv + self.op_agg_ms(p_rows, r_out, w_out, 0.0, workers=w_i)

                op_costs[i] = lp * ((1.0 - q_i) * cpu_equiv + q_i * gpu_unit_ms)
                op_vram_mibs[i] = q_i * (chunk_mib + b_bytes / (1024.0 ** 2) + agg_vram_mib)

            elif kind == "cpu_nested_loop":
                if len(op["children"]) == 2:
                    outer_op = ops[op["children"][0]]
                    inner_op = ops[op["children"][1]]
                    r_outer = _to_tensor(outer_op["out_rows"] * outer_op["loops"], zero)
                    r_inner = _to_tensor(inner_op["out_rows"], zero)
                    b_inner = r_inner * (_to_tensor(inner_op["out_width"], zero) + TUPLE_HEADER_BYTES)
                    mode = op.get("nl_inner_mode")
                    if mode == "materialized":
                        tot_nl_pairs = tot_nl_pairs + r_outer * r_inner
                        # 子计划已在其自身节点计过一次，这里只计物化写入与二次重扫/连接条件
                        op_costs[i] = self.op_nested_loop_ms(
                            r_outer, r_inner, b_inner, q_inner=1.0,
                            workers=w_i, is_indexed_cpu=False, inner_once_ms=0.0,
                        )
                    elif mode == "memoized":
                        tot_nl_pairs = tot_nl_pairs + r_outer
                        op_costs[i] = self.op_nested_loop_ms(
                            r_outer, r_inner, b_inner, q_inner=0.0,
                            workers=w_i, memoize_distinct_ratio=inner_op.get("memoize_hit_ratio", 0.5),
                        )
                    elif mode == "indexed_cpu":
                        tot_nl_pairs = tot_nl_pairs + r_outer * r_inner
                        # 若切换至 GPU 无索引扫描，内表行数回退为静态目录全表行数
                        full_inner_r = _to_tensor(
                            max(inner_op.get("table_rows", inner_op["scan_rows"]), inner_op["out_rows"]),
                            zero,
                        )
                        full_inner_b = full_inner_r * (_to_tensor(inner_op["out_width"], zero) + TUPLE_HEADER_BYTES)
                        q_in_node = q_vec[inner_op["idx"]]
                        # Bitmap Heap Scan 或带 Filter 的大表索引范围回表涉及随机堆页读取，按随机页放大计价
                        rand_mult = 1.0
                        if inner_op.get("is_bitmap_scan"):
                            rand_mult = 20.0
                        elif inner_op.get("has_filter") and float(inner_op.get("table_rows", 0.0)) >= 500_000.0:
                            rand_mult = 25.0
                        op_costs[i] = self.op_nested_loop_ms(
                            r_outer, full_inner_r, full_inner_b, q_inner=q_in_node,
                            workers=w_i, is_indexed_cpu=True,
                            indexed_match_rows=r_inner * rand_mult, inner_once_ms=0.0,
                        )
                    else:
                        tot_nl_pairs = tot_nl_pairs + r_outer * r_inner
                        op_costs[i] = r_outer * r_inner * self.hw["join"]["nl_qual_ms_per_pair"] / self.cpu_speedup(w_i, zero)

            elif kind == "cpu_merge_join":
                c_bytes = [
                    _to_tensor(ops[ci]["out_rows"] * (ops[ci]["out_width"] + TUPLE_HEADER_BYTES), zero)
                    for ci in op["children"]
                ]
                lb = c_bytes[0] if len(c_bytes) >= 1 else zero
                rb = c_bytes[1] if len(c_bytes) >= 2 else zero
                ob = r_out * (w_out + TUPLE_HEADER_BYTES)
                op_costs[i] = lp * self.op_merge_join_ms(lb, rb, ob, workers=w_i)

            elif kind == "cpu_agg":
                in_r = (
                    _to_tensor(ops[op["children"][0]]["out_rows"], zero)
                    if op["children"] else r_out
                )
                op_costs[i] = lp * self.op_agg_ms(
                    in_r, r_out, w_out, q_i, workers=w_i,
                    agg_strategy=op.get("agg_strategy", "Hashed"),
                )

            elif kind == "cpu_sort":
                in_r = (
                    _to_tensor(ops[op["children"][0]]["out_rows"], zero)
                    if op["children"] else r_out
                )
                # 若位于 Limit 下（Top-N Heapsort），按堆维护复杂度缩减排序开销
                parent_idx = parent_of.get(i)
                if parent_idx is not None and ops[parent_idx]["node_type"] == "Limit":
                    limit_k = max(1.0, float(ops[parent_idx]["out_rows"]))
                    heap_ratio = math.log1p(min(float(in_r.detach().item()), limit_k)) / max(
                        math.log1p(max(float(in_r.detach().item()), 1.0)), 1.0,
                    )
                    op_costs[i] = lp * self.op_sort_ms(in_r, w_out, workers=w_i) * max(0.15, heap_ratio)
                else:
                    op_costs[i] = lp * self.op_sort_ms(in_r, w_out, workers=w_i)

            elif kind == "cpu_gather":
                op_costs[i] = self.op_gather_ms(r_out, w_out, workers=w_i)

            else:
                op_costs[i] = zero

        # 积木 2 & 3：计算全部跨设备边传输与边界解包耗时
        xfer_total = zero
        exp_switches = zero
        sum_f_eff = zero
        for e_idx, e in enumerate(edges):
            u, v = e["src"], e["dst"]
            if not (ops[u]["executed"] and ops[v]["executed"]):
                continue
            q_u, q_v = q_vec[u], q_vec[v]
            f_uv = f_vec[e_idx]
            w_edge = (
                _to_tensor(workers_override, zero)
                if workers_override is not None
                else _to_tensor(ops[v]["workers"], zero)
            )
            sw = self.smooth_switch(q_u, q_v)
            exp_switches = exp_switches + sw
            sum_f_eff = sum_f_eff + f_uv * q_u * q_v

            # 若为 CPU 侧向 GPU 侧供电或 GPU 侧向 CPU 侧回传，计入边界传输与 KDS 解包
            # 若目标节点为根上的 Passthrough（如 Limit），向上穿透直到实际物理消费者，或直接在 GPU->CPU 边计一次
            e_cost = self.edge_transfer_ms(
                e["edge_bytes"], e["edge_rows"], q_u, q_v, f_uv,
                workers=w_edge, residency_u=e["residency_src"],
                include_kds_unpack=True,
            )
            xfer_total = xfer_total + e_cost
            diff_d2h = F.relu(q_u - q_v)
            tot_d2h_bytes = tot_d2h_bytes + diff_d2h * _to_tensor(e["edge_bytes"], zero)

        # 根节点若仍在 GPU，需计一次最终输出回传主机
        root_op = ops[plan_ir["root_idx"]]
        if root_op["executed"]:
            q_root = q_vec[plan_ir["root_idx"]]
            root_bytes = root_op["out_rows"] * (root_op["out_width"] + TUPLE_HEADER_BYTES)
            root_w = (
                _to_tensor(workers_override, zero)
                if workers_override is not None
                else _to_tensor(root_op["workers"], zero)
            )
            xfer_total = xfer_total + self.edge_transfer_ms(
                root_bytes, root_op["out_rows"], q_root, 0.0, 0.0,
                workers=root_w, include_kds_unpack=True,
            )

        # 积木 4：路径相关显存时间线（以每个 GPU 节点及其直接存活子工作集作为活跃快照）
        base_mib = torch.tensor(float(mem_cfg["base_mib"]), dtype=ref_dtype, device=ref_dev)
        snapshots = [base_mib]
        for op in ops:
            i = op["idx"]
            if not op["executed"]:
                continue
            live_i = base_mib + op_vram_mibs[i]
            for ci in op["children"]:
                live_i = live_i + op_vram_mibs[ci]
            snapshots.append(live_i)
        # 同时纳入整树并发 GPU 活跃上限快照（防止连续 0.55+0.55 场景遗漏同驻算子）
        total_gpu_ws = base_mib + torch.stack(op_vram_mibs).sum() if op_vram_mibs else base_mib
        snapshots.append(total_gpu_ws)
        timeline_t = torch.stack(snapshots)
        peak_mib = self.peak_vram_mib(timeline_t, hard=hard)
        mem_penalty, conformal_alpha = self.mem_barrier_ms(peak_mib, conformal=conformal)

        # 积木 5：并发干扰倍率
        m_conc = self.concurrency_multiplier(
            concurrency_gpu_load, concurrency_cpu_load, q_vec,
        )
        op_stack = torch.stack(op_costs) if op_costs else zero.unsqueeze(0)
        op_total = (op_stack * m_conc).sum()

        white_ms = (op_total + xfer_total + multipass_total + mem_penalty) * conformal_alpha
        white_ms = white_ms.clamp(min=1e-4)

        # 构造 14 维对数压缩计划汇总特征
        n_exec = max(1, sum(1 for op in ops if op["executed"]))
        avg_width = sum_width / max(1, n_width)
        mean_q = q_vec.mean()
        mean_f = sum_f_eff / max(1, len(edges))
        vram_ratio = peak_mib / float(mem_cfg["vram_cap_mib"])
        w_ratio = _to_tensor(
            workers_override if workers_override is not None else plan_ir["max_workers"], zero,
        ) / max(1.0, float(self.hw["parallel"]["max_workers"]))
        conc_rho = self.smooth_max(
            _to_tensor(concurrency_gpu_load, zero), _to_tensor(concurrency_cpu_load, zero),
        )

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
            exp_switches / n_exec,
            mean_f,
            vram_ratio,
            w_ratio,
            conc_rho,
        ])

        total_ms = self.forward(white_ms, raw_feats)
        residual_delta = (total_ms / white_ms) - 1.0

        discrete_check = None
        if hard:
            snap_floats = [float(s.detach().item()) for s in snapshots]
            discrete_check = self.verify_discrete_memory(
                snap_floats,
                gpu_join_build_bytes_hard,
                pinned_threshold_mib=pin_thresh,
                single_gpu_multipass=sg_mp,
            )

        return {
            "total_ms": total_ms,
            "white_ms": white_ms,
            "residual_delta": residual_delta,
            "op_ms": op_total,
            "xfer_ms": xfer_total,
            "multipass_ms": multipass_total,
            "mem_barrier_ms": mem_penalty,
            "peak_vram_mib": peak_mib,
            "plan_features": raw_feats,
            "discrete_check": discrete_check,
        }

    def evaluate_soft(self, plan_ir: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """连续松弛模式：允许 q、f 等决策变量开启 requires_grad=True 做端到端反向传播。"""
        kwargs["hard"] = False
        return self.evaluate_plan_ir(plan_ir, **kwargs)

    def evaluate_hard(self, plan_ir: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """离散硬计划复核模式：纯 0/1 决策、精确显存峰值与精确 ceil 分区校验。"""
        kwargs["hard"] = True
        return self.evaluate_plan_ir(plan_ir, **kwargs)

    def forward(self, t_white_ms: torch.Tensor, plan_feats: torch.Tensor) -> torch.Tensor:
        if not self.use_residual:
            return t_white_ms
        normed = (plan_feats - self.feat_mean) / self.feat_std.clamp(min=1e-6)
        raw = self.residual_mlp(normed).squeeze(-1)
        delta = self.residual_bound * torch.tanh(raw)
        return t_white_ms * (1.0 + delta)


# ---------------------------------------------------------------------------
# 向后兼容导出层（由 configs/hardware_config.json 动态初始化，不破坏 search.py 与旧测试）
# ---------------------------------------------------------------------------

def _load_default_hw() -> dict[str, Any]:
    return load_hardware_config(DEFAULT_HARDWARE_CONFIG)


_HW = _load_default_hw()

MS_PER_COST: float = float(_HW["pg_unit"]["ms_per_cost"])
PCIE_GB_S: float = float(_HW["pcie"]["h2d_gb_per_s"])
CACHE_FACTOR: float = float(_HW["scan"]["cache_factor"])
FUSION_FACTOR: float = float(_HW["operators"]["fusion_factor"])
JOIN_BUILD_MS_PER_MIB: float = float(_HW["join"]["gpu_join_build_ms_per_b"]) * (1024.0 ** 2)

SCAN = {
    "cpu": {
        "startup": float(_HW["scan"]["cpu_scan_startup_ms"]),
        "ms_per_mrow": float(_HW["scan"]["cpu_ms_per_row"]) * 1e6,
    },
    "gpu": {
        "startup": float(_HW["scan"]["gpu_scan_startup_ms"]),
        "ms_per_mrow": float(_HW["scan"]["gpu_ms_per_row"]) * 1e6,
    },
}
JOIN = {
    "startup": float(_HW["join"]["gpu_join_startup_ms"]),
    "cpu_startup": float(_HW["join"]["cpu_join_startup_ms"]),
    "ms_per_mib": JOIN_BUILD_MS_PER_MIB,
}
PEAK_MEM = {
    "base_mib": float(_HW["memory"]["base_mib"]),
    "mib_per_group": float(_HW["memory"]["mib_per_group"]),
}
PARALLEL = {
    "A": float(_HW["parallel"]["par_A"]),
    "b": float(_HW["parallel"]["par_b"]),
}
PINNED = {
    "min_threshold_mib": 1.0,
    "min_partition_mib": float(_HW["memory"]["pinned"]["min_partition_mib"]),
    "n_gpus": int(_HW["memory"]["pinned"]["n_gpus"]),
    "max_partitions_single_gpu_multipass": int(
        _HW["memory"]["pinned"]["max_partitions_single_gpu_multipass"]
    ),
}
PARALLEL_RULE = {
    "min_table_rows": float(_HW["parallel"]["default_rule_min_rows"]),
    "workers": int(_HW["parallel"]["default_rule_workers"]),
}

_DEFAULT_MODEL: GreyBoxHeteroCostModel | None = None


def _get_default_model() -> GreyBoxHeteroCostModel:
    global _DEFAULT_MODEL
    if _DEFAULT_MODEL is None:
        _DEFAULT_MODEL = GreyBoxHeteroCostModel(_HW, use_residual=False)
    return _DEFAULT_MODEL


def ms_to_pg(ms: float) -> float:
    """毫秒换算为 PostgreSQL 代价单位。"""
    return float(ms) / MS_PER_COST


def pg_to_ms(cost: float) -> float:
    """PostgreSQL 代价单位换算为毫秒。"""
    return float(cost) * MS_PER_COST


def parallel_workers(max_table_rows: float) -> int:
    """并行度规则：最大表行数达到阈值时启用默认 worker 数。"""
    return PARALLEL_RULE["workers"] if max_table_rows >= PARALLEL_RULE["min_table_rows"] else 0


def scan_ms(
    device: str, rows: float, workers: int = 0, cache_hit: bool = False, row_width: float = 0.0,
) -> float:
    """扫描时间兼容接口：缓存仅作用于工作项，负行数自动归零，双精度计算保障线性精度。"""
    model = _get_default_model()
    q = torch.tensor(1.0 if device == "gpu" else 0.0, dtype=torch.float64)
    r = torch.tensor(max(0.0, float(rows)), dtype=torch.float64)
    w = torch.tensor(float(row_width), dtype=torch.float64)
    with torch.no_grad():
        return float(
            model.op_scan_ms(
                r, w, q,
                workers=float(max(0, workers)),
                cache_hit=1.0 if cache_hit else 0.0,
                to_cpu=0.0,
            ).item()
        )


def transfer_ms(nbytes: float, direction: str = "h2d") -> float:
    """纯 PCIe 传输时间（Byte 与 ms 基准单位）。"""
    b = max(0.0, float(nbytes))
    if b <= 0.0:
        return 0.0
    pcie = _HW["pcie"]
    bw = pcie["d2h_b_per_ms"] if direction == "d2h" else pcie["h2d_b_per_ms"]
    return b / bw + float(pcie["dma_startup_ms"])


def peak_mib(num_groups: float) -> float:
    """聚合峰值显存估算（MiB）。"""
    return PEAK_MEM["base_mib"] + max(0.0, float(num_groups)) * PEAK_MEM["mib_per_group"]


def pinned_plan(
    buffer_bytes: float,
    threshold_mib: float,
    partition_mib: float,
    n_gpus: int,
    *,
    single_gpu_multipass: bool = False,
) -> dict[str, Any]:
    """Pinned 内层缓冲精确分区与重扫次数校验（修复旧版 rescans 恒 <= 1 的缺陷）。"""
    mib = max(0.0, float(buffer_bytes)) / (1024.0 ** 2)
    if threshold_mib <= 0.0 or mib < threshold_mib:
        return {"triggered": False, "partitions": 0, "rescans": 1, "supported": True}
    part = max(float(partition_mib), PINNED["min_partition_mib"])
    divisor = max(1, math.ceil(mib / part))
    max_parts = (
        max(PINNED["max_partitions_single_gpu_multipass"], n_gpus)
        if single_gpu_multipass
        else max(1, n_gpus)
    )
    supported = divisor <= max_parts
    rescans = math.ceil(divisor / max(1, n_gpus))
    return {
        "triggered": True,
        "partitions": divisor,
        "rescans": rescans,
        "supported": supported,
    }


def join_ms(
    build_bytes: float,
    workers: int = 0,
    device: str = "gpu",
    probe_bytes: float = 0.0,
    out_bytes: float = 0.0,
) -> float:
    """连接时间兼容接口：CPU 与 GPU 彻底分离，CPU 不含 GPU 启动费与 PCIe 传输。"""
    model = _get_default_model()
    q = 1.0 if device == "gpu" else 0.0
    with torch.no_grad():
        return float(
            model.op_join_ms(
                max(0.0, float(build_bytes)),
                max(0.0, float(probe_bytes)),
                max(0.0, float(out_bytes)),
                q,
                workers=float(max(0, workers)),
                to_cpu=0.0,
            ).item()
        )


def interference(ms: float, n: int, device: str = "gpu") -> float:
    """并发干扰倍率兼容接口：基于负载比二次分段公式，不再按 SQL 名称硬编码。"""
    if n <= 1:
        return float(ms)
    model = _get_default_model()
    q = 1.0 if device == "gpu" else 0.0
    rho_g = float(n) if device == "gpu" else 0.0
    rho_c = float(n) if device != "gpu" else 0.0
    with torch.no_grad():
        mult = float(model.concurrency_multiplier(rho_g, rho_c, q).item())
    return float(ms) * mult


def estimate(plan: dict[str, Any], n_concurrent: int = 1) -> float:
    """估算执行计划耗时：支持完整 EXPLAIN 计划树或简化字典。"""
    model = _get_default_model()
    if "Node Type" in plan:
        ir = extract_plan_ir(plan, card_source="plan")
        with torch.no_grad():
            res = model.evaluate_hard(
                ir,
                concurrency_gpu_load=float(n_concurrent),
                concurrency_cpu_load=0.0,
            )
        return float(res["total_ms"].item())

    dev = plan.get("device", "gpu")
    workers = int(plan.get("workers", 0))
    total = 0.0
    if plan.get("rows") is not None:
        total += scan_ms(
            dev,
            plan["rows"],
            workers=workers,
            cache_hit=bool(plan.get("cache_hit", False)),
            row_width=float(plan.get("row_width", 0.0)),
        )
    if plan.get("build_bytes"):
        total += join_ms(
            plan["build_bytes"],
            workers=workers,
            device=dev,
            probe_bytes=float(plan.get("probe_bytes", 0.0)),
            out_bytes=float(plan.get("out_bytes", 0.0)),
        )
    return interference(total, n_concurrent, device=dev)
