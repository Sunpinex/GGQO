# -*- coding: utf-8 -*-
"""阶段 8：联合连续表示、合法二叉连接计划解码与可执行目标编解码。

核心职责：
1. 从真实 SQL、目录统计与阶段 5 冻结能力掩码构建 QueryGraph（含 TOAST 禁 GPU 表与 GPU 预聚合掩码）；
2. 定义硬规模上限 DecodeLimits 与合法二叉连接树 DiscretePlan（支持单表、左深树及任意浓密树）；
3. 实现 ggqo.plan.v1 目标计划的双向编解码（DiscretePlan <-> ggqo.plan.v1 <-> pg_strom.device_map）；
4. 保留与旧测试和阶段 9 脚手架兼容的 Solution / decode / project_solution 接口。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import baseline_coverage as _bc
from . import plan as _plan

DEVICES = ("cpu", "gpu")
GPU_ALGOS = ("hash", "nestloop")
CPU_ALGOS = ("hash", "merge", "nestloop")
ALL_ALGOS = ("hash", "merge", "nestloop")
WORKER_CHOICES = (0, 2)
SUPPORTED_JOIN_TYPES = ("inner", "left")
ENFORCEABLE_GPU_ALGOS = ("hash",)
ENFORCEABLE_CPU_ALGOS = ("hash", "merge", "nestloop")

# 阶段 5 实证冻结：pg_strom.cpu_fallback=off 下 JOB movie_info.info 含压缩/外置 TOAST 文本，不能在 GPU 扫描
DEFAULT_TOAST_CPU_TABLES = frozenset({"movie_info"})


@dataclass(frozen=True)
class DecodeLimits:
    max_relations: int = 12
    max_candidates: int = 100000
    max_tree_depth: int = 12


def spanning_tree_count(graph: "QueryGraph") -> int:
    """用 Kirchhoff 矩阵-树定理精确计算连接图的生成树个数（避免完全图公式 n^(n-2) 虚高）。"""
    n = graph.n
    if n <= 1:
        return 1
    cache_key = (n, len(graph.predicates))
    cached = getattr(graph, "_spanning_tree_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    if not graph.is_connected():
        graph._spanning_tree_cache = (cache_key, 0)
        return 0
    lap = np.zeros((n, n), dtype=np.float64)
    for i, j in graph.predicates:
        if 0 <= i < n and 0 <= j < n and i != j:
            lap[i, i] += 1.0
            lap[j, j] += 1.0
            lap[i, j] -= 1.0
            lap[j, i] -= 1.0
    sign, logdet = np.linalg.slogdet(lap[1:, 1:])
    if sign <= 0 or not np.isfinite(logdet):
        ans = 0
    elif logdet > 40.0:
        ans = 10**18
    else:
        ans = max(1, int(round(float(np.exp(logdet)))))
    graph._spanning_tree_cache = (cache_key, ans)
    return ans


def check_decode_limits(graph: "QueryGraph", limits: DecodeLimits | None) -> tuple[bool, list[str], int]:
    """检查关系数与真实连接图生成树候选规模上限（§11.3 阶段 8 第 6 项）。"""
    n = graph.n
    candidates = spanning_tree_count(graph)
    problems: list[str] = []
    if limits is not None:
        if n > limits.max_relations:
            problems.append(f"relation-cap:{n}>{limits.max_relations}")
        if candidates > limits.max_candidates:
            problems.append(f"candidate-cap:{candidates}>{limits.max_candidates}")
    return (len(problems) == 0, problems, candidates)


@dataclass
class QueryGraph:
    relations: list[str]
    predicates: dict[tuple[int, int], str]
    rows: dict[str, int | float] = field(default_factory=dict)
    join_types: dict[tuple[int, int], str] = field(default_factory=dict)
    outer_refs: list[int] = field(default_factory=list)
    subplan_relations: list[int] = field(default_factory=list)
    sql_sha256: str | None = field(default=None, kw_only=True)
    capability_mask: dict | None = field(default=None, kw_only=True, repr=False, compare=False)
    bench: str = field(default="", kw_only=True)
    query_id: str = field(default="", kw_only=True)
    table_names: dict[str, str] = field(default_factory=dict, kw_only=True)
    widths: dict[str, float] = field(default_factory=dict, kw_only=True)
    scan_row_bytes: dict[str, float] = field(default_factory=dict, kw_only=True)
    base_rows: dict[str, float] = field(default_factory=dict, kw_only=True)
    local_predicates: dict[str, list[str]] = field(default_factory=dict, kw_only=True)
    edge_predicates_all: dict[tuple[int, int], list[str]] = field(default_factory=dict, kw_only=True)
    edge_key_info: dict[tuple[int, int], list[dict[str, Any]]] = field(default_factory=dict, kw_only=True)
    indexed_columns: dict[str, frozenset[str]] = field(default_factory=dict, kw_only=True)
    has_aggregation: bool = field(default=False, kw_only=True)
    enforce_toast_mask: bool = field(default=True, kw_only=True)
    cache_available_tables: frozenset[str] = field(default_factory=frozenset, kw_only=True)
    gpu_preaggregation_allowed: bool = field(default=True, init=False)
    cpu_only_aliases: frozenset[str] = field(default_factory=frozenset, init=False)
    _frozen_constraints: tuple[dict, ...] = field(default=(), init=False, repr=False, compare=False)
    _alias_to_idx: dict[str, int] = field(default_factory=dict, init=False, repr=False, compare=False)
    _spanning_tree_cache: tuple[tuple[int, int], int] | None = field(default=None, init=False, repr=False, compare=False)
    _cut_static_cache: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _cut_pred_cache: dict[tuple[int, int], tuple[bool, bool]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _index_fanout_cache: dict[tuple[int, int], float | None] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self):
        self._alias_to_idx = {a: i for i, a in enumerate(self.relations)}
        self.predicates = {tuple(sorted(k)): v for k, v in self.predicates.items()}
        self.join_types = {tuple(sorted(k)): v for k, v in self.join_types.items()}
        self.edge_predicates_all = {
            tuple(sorted(k)): list(v) for k, v in self.edge_predicates_all.items()
        }
        self.edge_key_info = {
            tuple(sorted(k)): list(v) for k, v in self.edge_key_info.items()
        }
        for key, pred in self.predicates.items():
            self.join_types.setdefault(key, "inner")
            self.edge_predicates_all.setdefault(key, [pred])
        for rel in self.relations:
            self.table_names.setdefault(rel, rel)

        if self.sql_sha256 is not None and (
            not isinstance(self.sql_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.sql_sha256)
        ):
            raise ValueError("SQL SHA-256 须为 64 位小写十六进制字符串")

        cpu_only: set[str] = set()
        if self.enforce_toast_mask:
            for alias in self.relations:
                if self.table_names.get(alias, alias) in DEFAULT_TOAST_CPU_TABLES:
                    cpu_only.add(alias)

        if self.capability_mask is not None:
            if self.sql_sha256 is None:
                raise ValueError("使用阶段 5 能力掩码须提供 SQL SHA-256")
            if (not isinstance(self.capability_mask, dict)
                    or self.capability_mask.get("schema") != "ggqo.stage5.capability-mask.v1"
                    or not isinstance(self.capability_mask.get("queries"), dict)):
                raise ValueError("阶段 5 能力掩码格式无效")

            entries = self.capability_mask["queries"]
            if self.sql_sha256 in entries:
                entry = entries[self.sql_sha256]
                if (not isinstance(entry, dict) or entry.get("gpu_preaggregation") is not False
                        or not isinstance(entry.get("evidence"), list) or not entry["evidence"]):
                    raise ValueError("SQL 的 GPU 预聚合排除条目须提供证据")
                self.gpu_preaggregation_allowed = False

            frozen = self.capability_mask.get("frozen_constraints", [])
            if not isinstance(frozen, list) or any(not isinstance(entry, dict) for entry in frozen):
                raise ValueError("阶段 5 冻结指派边界格式无效")
            constraints = []
            for entry in frozen:
                if entry.get("sql_sha256") != self.sql_sha256:
                    continue
                module_hash = entry.get("host_module_sha256")
                data_profile = entry.get("data_profile")
                target = entry.get("target_plan")
                settings = entry.get("gucs")
                if (not isinstance(module_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", module_hash)
                        or not isinstance(data_profile, str) or not data_profile.strip()
                        or not isinstance(target, dict) or target.get("schema") != "ggqo.plan.v1"
                        or not isinstance(target.get("operators"), list) or not target["operators"]
                        or not isinstance(settings, dict) or not settings
                        or not isinstance(entry.get("evidence"), dict) or not entry["evidence"]
                        or entry.get("kind") not in ("join", "preagg", "workers", "storage")):
                    raise ValueError("冻结指派边界须绑定目标、宿主、数据、会话设置及证据")
                constraints.append(entry)
                if entry.get("kind") == "storage":
                    ev_rel = (entry.get("evidence") or {}).get("relation")
                    if isinstance(ev_rel, str):
                        for alias in self.relations:
                            if self.table_names.get(alias, alias) == ev_rel or alias == ev_rel:
                                cpu_only.add(alias)
                    for op in target.get("operators", []):
                        if op.get("kind") == "scan" and op.get("device") == "gpu":
                            for alias in op.get("aliases", []):
                                if self.table_names.get(alias, alias) in DEFAULT_TOAST_CPU_TABLES:
                                    cpu_only.add(alias)
            self._frozen_constraints = tuple(constraints)

        self.cpu_only_aliases = frozenset(cpu_only)

    def frozen_placement_constraint(self, target_plan: dict, *, host_module_sha256: str,
                                    data_profile: str, gucs: dict) -> dict | None:
        """查找阶段 5 在完全相同实验条件下记录的指派边界。"""
        return next((entry for entry in self._frozen_constraints
                     if entry["target_plan"] == target_plan
                     and entry["host_module_sha256"] == host_module_sha256
                     and entry["data_profile"] == data_profile
                     and entry["gucs"] == gucs), None)

    @property
    def n(self) -> int:
        return len(self.relations)

    def alias_index(self, alias: str) -> int:
        idx = self._alias_to_idx.get(alias)
        if idx is not None:
            return idx
        return self.relations.index(alias)

    def can_scan_on_gpu(self, alias: str) -> bool:
        return alias not in self.cpu_only_aliases

    def can_cache_on_gpu(self, alias: str) -> bool:
        if not self.cache_available_tables:
            return False
        if not self.can_scan_on_gpu(alias):
            return False
        return (
            alias in self.cache_available_tables
            or self.table_names.get(alias, alias) in self.cache_available_tables
        )

    def edge_pred(self, a: int, b: int) -> str | None:
        return self.predicates.get(tuple(sorted((a, b))))

    def inner_leaf_index_fanout(
        self,
        outer_indices: set[int] | list[int] | tuple[int, ...],
        inner_idx: int,
    ) -> float | None:
        """若内侧基表在跨割等值连接键上具前导 B-tree 索引，返回每次索引探查的物理回表行数（base_rows / ndv）；无索引返回 None。"""
        outer_mask = 0
        for oi in outer_indices:
            outer_mask |= (1 << oi)
        ck = (outer_mask, inner_idx)
        if ck in self._index_fanout_cache:
            return self._index_fanout_cache[ck]
        inner_alias = self.relations[inner_idx]
        idx_cols = self.indexed_columns.get(inner_alias)
        if not idx_cols:
            self._index_fanout_cache[ck] = None
            return None
        base_r = max(1.0, float(self.base_rows.get(inner_alias, self.rows.get(inner_alias, 1.0))))
        best_fanout: float | None = None
        for oi in outer_indices:
            key = (oi, inner_idx) if oi < inner_idx else (inner_idx, oi)
            for kinfo in self.edge_key_info.get(key, ()):
                col_map = kinfo.get("cols") or {}
                col_name = col_map.get(inner_alias)
                if col_name and col_name in idx_cols:
                    # 若内表该索引列本身为唯一主键则 fanout=1；若为复合主键前导列（如 store_sales.ss_item_sk），取 base_rows / ndv_inner
                    col_ndv = max(1.0, float(kinfo.get("col_ndvs", {}).get(inner_alias, kinfo.get("ndv", base_r))))
                    fanout = max(1.0, base_r / col_ndv)
                    if best_fanout is None or fanout < best_fanout:
                        best_fanout = fanout
        self._index_fanout_cache[ck] = best_fanout
        return best_fanout

    def inner_leaf_has_index(
        self,
        outer_indices: set[int] | list[int] | tuple[int, ...],
        inner_idx: int,
    ) -> bool:
        """检查内侧基表叶节点在跨割等值连接键上是否具备 PostgreSQL 真实前导 B-tree 索引。"""
        return self.inner_leaf_index_fanout(outer_indices, inner_idx) is not None

    def has_pred_and_eq_between_masks(self, l_mask: int, r_mask: int) -> tuple[bool, bool]:
        ck = (l_mask, r_mask) if l_mask <= r_mask else (r_mask, l_mask)
        cached = self._cut_pred_cache.get(ck)
        if cached is not None:
            return cached
        has_pred = False
        has_eq = False
        tm = l_mask
        while tm:
            lb = tm & -tm
            u = lb.bit_length() - 1
            tm ^= lb
            rm = r_mask
            while rm:
                rb = rm & -rm
                v = rb.bit_length() - 1
                rm ^= rb
                key = (u, v) if u < v else (v, u)
                plist = self.edge_predicates_all.get(key)
                if plist:
                    has_pred = True
                    if not has_eq and any("=" in p for p in plist):
                        has_eq = True
                elif key in self.predicates:
                    has_pred = True
                    if not has_eq and "=" in self.predicates[key]:
                        has_eq = True
        ans = (has_pred, has_eq)
        self._cut_pred_cache[ck] = ans
        return ans

    def predicates_between(self, left_indices: set[int] | tuple[int, ...],
                           right_indices: set[int] | tuple[int, ...]) -> list[str]:
        preds: list[str] = []
        for i in sorted(left_indices):
            for j in sorted(right_indices):
                key = (i, j) if i < j else (j, i)
                if key in self.edge_predicates_all:
                    preds.extend(self.edge_predicates_all[key])
                elif key in self.predicates:
                    preds.append(self.predicates[key])
        return preds

    def cut_static_info(self, l_mask: int, r_mask: int) -> dict[str, Any]:
        """缓存跨左右子集割的静态边与等价类结构，避免梯度循环中重复扫描图与构造字典。"""
        ck = (l_mask, r_mask) if l_mask <= r_mask else (r_mask, l_mask)
        cached = self._cut_static_cache.get(ck)
        if cached is not None:
            return cached

        ec_ndv: dict[int, float] = {}
        ec_nn: dict[int, float] = {}
        ec_pk: dict[int, float] = {}
        ec_edges: dict[int, list[tuple[int, int]]] = {}
        cross_edges: list[tuple[tuple[int, int], float]] = []
        pred_cnt = 0

        tm = l_mask
        while tm:
            lb = tm & -tm
            u = lb.bit_length() - 1
            tm ^= lb
            rm = r_mask
            while rm:
                rb = rm & -rm
                v = rb.bit_length() - 1
                rm ^= rb
                ek = (u, v) if u < v else (v, u)
                if ek not in self.predicates:
                    continue
                n_p = max(1, len(self.edge_predicates_all.get(ek, [self.predicates[ek]])))
                pred_cnt += n_p
                cross_edges.append((ek, float(n_p)))

                infos = self.edge_key_info.get(ek) or []
                if infos:
                    for info in infos:
                        ec_id = int(info["ec_id"])
                        ec_ndv[ec_id] = max(ec_ndv.get(ec_id, 1.0), float(info["ndv"]))
                        ec_nn[ec_id] = min(ec_nn.get(ec_id, 1.0), float(info["non_null_prob"]))
                        ec_pk[ec_id] = max(ec_pk.get(ec_id, 0.0), float(info["is_pk_fk"]))
                        ec_edges.setdefault(ec_id, []).append(ek)
                else:
                    fb_ec = -(u * 1000 + v + 1)
                    b_u = float(self.base_rows.get(self.relations[u], 1000.0))
                    b_v = float(self.base_rows.get(self.relations[v], 1000.0))
                    ec_ndv[fb_ec] = max(1.0, b_u, b_v)
                    ec_nn[fb_ec] = 1.0
                    ec_pk[fb_ec] = 0.0
                    ec_edges.setdefault(fb_ec, []).append(ek)

        ec_entries: list[tuple[float, tuple[tuple[int, int], ...]]] = []
        static_log_key_dom = 0.0
        static_log_non_null = 0.0
        pk_sum = 0.0
        for ec_id, ndv in ec_ndv.items():
            lndv = math.log(max(1.0, ndv))
            ec_entries.append((lndv, tuple(ec_edges[ec_id])))
            static_log_key_dom += lndv
            static_log_non_null += math.log(max(1e-4, ec_nn[ec_id]))
            pk_sum += ec_pk[ec_id]

        n_ecs = float(len(ec_ndv))
        info_out = {
            "pred_cnt": pred_cnt,
            "cross_edges": tuple(cross_edges),
            "ec_entries": tuple(ec_entries),
            "ew_sum": float(pred_cnt) if pred_cnt > 0 else 0.5,
            "log_key_dom": static_log_key_dom,
            "log_non_null": static_log_non_null,
            "pk_fk_frac": (pk_sum / n_ecs) if n_ecs > 0.0 else 0.0,
            "n_distinct_ecs": n_ecs,
        }
        self._cut_static_cache[ck] = info_out
        return info_out

    def cut_join_domain_stats(
        self,
        left_indices: list[int] | set[int] | tuple[int, ...],
        right_indices: list[int] | set[int] | tuple[int, ...],
        *,
        edge_weights: dict[tuple[int, int], torch.Tensor] | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> dict[str, torch.Tensor]:
        """按等价类去重统计跨左右子树的真实连接键 NDV 分母、非空率与 PK-FK 标志（处处可导）。"""
        dev = torch.device(device)

        def _t(v: float) -> torch.Tensor:
            return torch.tensor(float(v), dtype=dtype, device=dev)

        l_mask = 0
        for u in left_indices:
            l_mask |= (1 << u)
        r_mask = 0
        for v in right_indices:
            r_mask |= (1 << v)

        st = self.cut_static_info(l_mask, r_mask)
        if edge_weights is None:
            return {
                "log_key_dom": _t(st["log_key_dom"]),
                "log_non_null": _t(st["log_non_null"]),
                "pk_fk_frac": _t(st["pk_fk_frac"]),
                "n_distinct_ecs": _t(st["n_distinct_ecs"]),
                "ew_sum": _t(st["ew_sum"]),
            }

        if st["pred_cnt"] == 0:
            ew_sum = _t(0.5)
        else:
            ew_sum = torch.zeros((), dtype=dtype, device=dev)
            for ek, n_p in st["cross_edges"]:
                w_e = edge_weights.get(ek)
                if w_e is None:
                    ew_sum = ew_sum + n_p
                else:
                    if w_e.dtype != dtype or w_e.device != dev:
                        w_e = w_e.to(dtype=dtype, device=dev)
                    ew_sum = ew_sum + w_e * n_p

        if not st["ec_entries"]:
            return {
                "log_key_dom": _t(0.0),
                "log_non_null": _t(0.0),
                "pk_fk_frac": _t(0.0),
                "n_distinct_ecs": _t(0.0),
                "ew_sum": ew_sum,
            }

        log_key_dom = torch.zeros((), dtype=dtype, device=dev)
        for lndv, eks in st["ec_entries"]:
            if len(eks) == 1:
                w_e = edge_weights.get(eks[0])
                if w_e is None:
                    log_key_dom = log_key_dom + lndv
                else:
                    if w_e.dtype != dtype or w_e.device != dev:
                        w_e = w_e.to(dtype=dtype, device=dev)
                    log_key_dom = log_key_dom + w_e.clamp(min=0.1, max=2.0) * lndv
            else:
                ws = [
                    (edge_weights[ek].to(dtype=dtype, device=dev) if (edge_weights[ek].dtype != dtype or edge_weights[ek].device != dev) else edge_weights[ek])
                    if ek in edge_weights else _t(1.0)
                    for ek in eks
                ]
                w_ec = torch.stack(ws).mean().clamp(min=0.1, max=2.0)
                log_key_dom = log_key_dom + w_ec * lndv

        return {
            "log_key_dom": log_key_dom,
            "log_non_null": _t(st["log_non_null"]),
            "pk_fk_frac": _t(st["pk_fk_frac"]),
            "n_distinct_ecs": _t(st["n_distinct_ecs"]),
            "ew_sum": ew_sum,
        }

    def is_connected(self) -> bool:
        if self.n <= 1:
            return True
        adj: dict[int, list[int]] = {i: [] for i in range(self.n)}
        for i, j in self.predicates:
            adj[i].append(j)
            adj[j].append(i)
        seen: set[int] = set()
        stack = [0]
        while stack:
            u = stack.pop()
            if u not in seen:
                seen.add(u)
                stack.extend(v for v in adj[u] if v not in seen)
        return len(seen) == self.n


def load_column_stats(path: str | Path) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """读取由 pg_stats 导出的列级 n_distinct / null_frac 静态目录。"""
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    return dict(data.get("databases", {}))


def load_index_catalog(path: str | Path) -> dict[str, dict[str, dict[str, dict[str, bool]]]]:
    """读取由 pg_index 导出的前导索引列静态目录（用于真实刻画参数化索引嵌套循环可行性）。"""
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    return dict(data.get("databases", {}))


def build_query_graph_from_sql(
    sql: str | bytes,
    *,
    bench: str,
    query_id: str = "",
    catalog_stats: dict[str, dict[str, dict[str, Any]]] | None = None,
    column_stats: dict[str, dict[str, dict[str, dict[str, float]]]] | None = None,
    scan_rows: dict[str, float] | None = None,
    scan_widths: dict[str, float] | None = None,
    capability_mask: dict | None = None,
    enforce_toast_mask: bool = True,
    cache_available_tables: frozenset[str] | set[str] | tuple[str, ...] = (),
) -> QueryGraph:
    """从单条基准 SQL、静态目录统计和阶段 5 能力掩码构造 QueryGraph。"""
    raw = sql.encode("utf-8") if isinstance(sql, str) else sql
    sql_sha = hashlib.sha256(raw).hexdigest()
    root, reason = _bc._parse_benchmark(raw)
    if root is None:
        raise ValueError(f"无法解析 SQL ({bench}:{query_id}): {reason}")
    aliases, rel_names, shape_err = _bc._target_shape(bench, root)
    if shape_err is not None:
        raise ValueError(f"SQL 不符合平坦等值内连接形状 ({bench}:{query_id}): {shape_err}")

    bindings = dict(zip(aliases, rel_names))
    alias_to_idx = {a: i for i, a in enumerate(aliases)}

    def col_alias(col: Any) -> str | None:
        if not isinstance(col, _bc.exp.Column):
            return None
        if col.table:
            a = col.table.lower()
            return a if a in bindings else None
        prefixes = _bc._COLUMN_PREFIXES.get(bench, {})
        matches = [
            a for a, rel in bindings.items()
            if rel in prefixes and col.name.lower().startswith(prefixes[rel])
        ]
        if len(matches) == 1:
            return matches[0]
        if len(bindings) == 1:
            return next(iter(bindings))
        return None

    where = root.args.get("where")
    conditions = [where.this] if where is not None else []
    for join in root.args.get("joins") or []:
        if join.args.get("on") is not None:
            conditions.append(join.args["on"])

    edge_preds_all: dict[tuple[int, int], list[str]] = {}
    local_preds: dict[str, list[str]] = {a: [] for a in aliases}
    eq_pairs: list[tuple[tuple[str, str], tuple[str, str]]] = []
    for cond in conditions:
        for part in _bc._conjuncts(cond):
            sql_text = part.sql(dialect="postgres")
            if isinstance(part, _bc.exp.EQ):
                la, ra = col_alias(part.this), col_alias(part.expression)
                if la and ra and la != ra:
                    key = tuple(sorted((alias_to_idx[la], alias_to_idx[ra])))
                    edge_preds_all.setdefault(key, []).append(sql_text)
                    if isinstance(part.this, _bc.exp.Column) and isinstance(part.expression, _bc.exp.Column):
                        eq_pairs.append(((la, part.this.name.lower()), (ra, part.expression.name.lower())))
                    continue
            cols = list(part.find_all(_bc.exp.Column))
            involved = {a for c in cols if (a := col_alias(c)) is not None}
            if len(involved) == 1:
                local_preds[next(iter(involved))].append(sql_text)
            elif len(involved) == 2:
                ia, ib = sorted(alias_to_idx[a] for a in involved)
                edge_preds_all.setdefault((ia, ib), []).append(sql_text)

    # 对齐 PostgreSQL Equivalence Class 传递闭包：若 a.x = b.y 且 b.y = c.z，则推断等值连接边 a.x = c.z
    ec_parent: dict[tuple[str, str], tuple[str, str]] = {}

    def ec_find(x: tuple[str, str]) -> tuple[str, str]:
        ec_parent.setdefault(x, x)
        while ec_parent[x] != x:
            ec_parent[x] = ec_parent[ec_parent[x]]
            x = ec_parent[x]
        return x

    for lhs, rhs in eq_pairs:
        rl, rr = ec_find(lhs), ec_find(rhs)
        if rl != rr:
            ec_parent[rl] = rr
    ec_groups: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for node in list(ec_parent):
        ec_groups.setdefault(ec_find(node), []).append(node)

    # 加载列级 pg_stats 与静态前导索引目录
    if column_stats is None:
        default_cs = Path(__file__).resolve().parent.parent.parent / "configs" / "stage8_column_stats.json"
        column_stats = load_column_stats(default_cs)
    default_idx = Path(__file__).resolve().parent.parent.parent / "configs" / "stage9_index_catalog.json"
    db_indexes = load_index_catalog(default_idx).get(bench, {})
    indexed_columns: dict[str, frozenset[str]] = {
        alias: frozenset((db_indexes.get(rel) or {}).keys())
        for alias, rel in bindings.items()
    }
    db_cols = (column_stats or {}).get(bench, {})
    db_cat = (catalog_stats or {}).get(bench, {})

    def _col_ndv_info(alias: str, col: str) -> tuple[float, float, bool]:
        rel = bindings.get(alias, alias)
        cinfo = (db_cols.get(rel) or {}).get(col)
        if cinfo is not None:
            ndv = max(1.0, float(cinfo.get("ndv", 1.0)))
            nf = min(0.999, max(0.0, float(cinfo.get("null_frac", 0.0))))
            is_pk = float(cinfo.get("n_distinct_raw", 0.0)) == -1.0
            return ndv, nf, is_pk
        rt = max(1.0, float((db_cat.get(rel) or {}).get("reltuples", 1000.0)))
        return rt, 0.0, False

    edge_key_info: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for ec_id, members in enumerate(ec_groups.values()):
        members_sorted = sorted(set(members))
        for idx_a in range(len(members_sorted)):
            al_a, col_a = members_sorted[idx_a]
            ndv_a, nf_a, pk_a = _col_ndv_info(al_a, col_a)
            for idx_b in range(idx_a + 1, len(members_sorted)):
                al_b, col_b = members_sorted[idx_b]
                if al_a == al_b:
                    continue
                ndv_b, nf_b, pk_b = _col_ndv_info(al_b, col_b)
                key = tuple(sorted((alias_to_idx[al_a], alias_to_idx[al_b])))
                if key not in edge_preds_all:
                    edge_preds_all[key] = [f"{al_a}.{col_a} = {al_b}.{col_b}"]
                edge_key_info.setdefault(key, []).append({
                    "ec_id": ec_id,
                    "ndv": max(ndv_a, ndv_b),
                    "non_null_prob": max(1e-4, (1.0 - nf_a) * (1.0 - nf_b)),
                    "is_pk_fk": 1.0 if (pk_a or pk_b) else 0.0,
                    "cols": {al_a: col_a, al_b: col_b},
                    "col_ndvs": {al_a: ndv_a, al_b: ndv_b},
                })

    predicates = {k: " AND ".join(v) for k, v in edge_preds_all.items()}
    join_types = {k: "inner" for k in predicates}

    base_rows: dict[str, float] = {}
    rows: dict[str, float] = {}
    widths: dict[str, float] = {}
    scan_row_bytes: dict[str, float] = {}
    for alias, rel in bindings.items():
        st = db_cat.get(rel) or {}
        br = float(st.get("reltuples", 1000.0))
        bw = float(st.get("avg_row_bytes", 64.0))
        base_rows[alias] = max(1.0, br)
        scan_row_bytes[alias] = max(4.0, bw)
        if scan_rows is not None and alias in scan_rows:
            rows[alias] = max(0.0, float(scan_rows[alias]))
        else:
            rows[alias] = base_rows[alias]
        if scan_widths is not None and alias in scan_widths:
            widths[alias] = max(4.0, float(scan_widths[alias]))
        else:
            widths[alias] = max(4.0, bw)

    has_agg = bool(root.find(_bc.exp.AggFunc) or root.args.get("group") is not None)

    return QueryGraph(
        relations=list(aliases),
        predicates=predicates,
        rows=rows,
        join_types=join_types,
        sql_sha256=sql_sha,
        capability_mask=capability_mask,
        bench=bench,
        query_id=str(query_id),
        table_names=bindings,
        widths=widths,
        scan_row_bytes=scan_row_bytes,
        base_rows=base_rows,
        local_predicates=local_preds,
        edge_predicates_all=edge_preds_all,
        edge_key_info=edge_key_info,
        indexed_columns=indexed_columns,
        has_aggregation=has_agg,
        enforce_toast_mask=enforce_toast_mask,
        cache_available_tables=frozenset(cache_available_tables),
    )


def build_query_graph_from_file(
    sql_path: str | Path,
    *,
    bench: str,
    query_id: str = "",
    catalog_stats: dict[str, dict[str, dict[str, Any]]] | None = None,
    column_stats: dict[str, dict[str, dict[str, dict[str, float]]]] | None = None,
    scan_rows: dict[str, float] | None = None,
    scan_widths: dict[str, float] | None = None,
    capability_mask: dict | None = None,
    enforce_toast_mask: bool = True,
    cache_available_tables: frozenset[str] | set[str] | tuple[str, ...] = (),
) -> QueryGraph:
    return build_query_graph_from_sql(
        Path(sql_path).read_bytes(),
        bench=bench,
        query_id=query_id,
        catalog_stats=catalog_stats,
        column_stats=column_stats,
        scan_rows=scan_rows,
        scan_widths=scan_widths,
        capability_mask=capability_mask,
        enforce_toast_mask=enforce_toast_mask,
        cache_available_tables=cache_available_tables,
    )


@dataclass
class JoinTreeNode:
    """合法二叉连接树节点（叶节点为基表扫描，内部节点为有序外/内二元连接）。"""
    aliases: tuple[str, ...]
    device: str                             # "cpu" | "gpu"
    rel_idx: int | None = None              # 叶节点有效
    residency: str = "host"                 # 叶节点有效："host" | "cached"
    outer: "JoinTreeNode | None" = None     # 内部节点有效（探测侧/外侧）
    inner: "JoinTreeNode | None" = None     # 内部节点有效（构建侧/内侧）
    algorithm: str | None = None            # 内部节点有效："hash" | "merge" | "nestloop"
    predicates: tuple[str, ...] = ()        # 内部节点有效
    join_type: str = "inner"                # 内部节点有效
    fused_with_outer: bool = False          # 内部节点有效
    join_idx: int | None = None             # 内部节点在连续向量中的连接槽位索引（Kruskal 合并序号）
    direction_swapped: bool = False         # 解码时是否已因 join_direction > 0 交换过 outer/inner

    @property
    def is_leaf(self) -> bool:
        return self.outer is None and self.inner is None

    @property
    def depth(self) -> int:
        if self.is_leaf:
            return 1
        assert self.outer is not None and self.inner is not None
        return 1 + max(self.outer.depth, self.inner.depth)

    def iter_postorder(self):
        if not self.is_leaf:
            assert self.outer is not None and self.inner is not None
            yield from self.outer.iter_postorder()
            yield from self.inner.iter_postorder()
        yield self


@dataclass
class DiscretePlan:
    """完整的合法离散计划，可直接导出为 ggqo.plan.v1 目标计划并校验宿主约束。"""
    root: JoinTreeNode
    preagg_device: str | None
    workers: int
    residency: dict[str, str]
    pinned_threshold_mib: float = 0.0
    tree_edges: tuple[tuple[str, str], ...] = ()
    legal: bool = True
    problems: list[str] = field(default_factory=list)

    def to_target_plan(self) -> dict[str, Any]:
        """转换为可被 ggqo.plan.target_device_map 与 runner.run_case 接收的 ggqo.plan.v1。"""
        operators: list[dict[str, Any]] = []
        for node in self.root.iter_postorder():
            if node.is_leaf:
                operators.append({
                    "kind": "scan",
                    "aliases": list(node.aliases),
                    "device": node.device,
                })
            else:
                assert node.outer is not None and node.inner is not None
                entry: dict[str, Any] = {
                    "kind": "join",
                    "aliases": sorted(node.aliases),
                    "input_aliases": [sorted(node.outer.aliases), sorted(node.inner.aliases)],
                    "device": node.device,
                    "algorithm": node.algorithm or "hash",
                }
                if entry["algorithm"] == "hash":
                    entry["build_aliases"] = sorted(node.inner.aliases)
                operators.append(entry)
        if self.preagg_device is not None:
            operators.append({
                "kind": "preagg",
                "aliases": sorted(self.root.aliases),
                "device": self.preagg_device,
            })
        return {
            "schema": "ggqo.plan.v1",
            "operators": operators,
            "workers": int(self.workers),
        }

    def to_device_map(self, *, exact_join_order: bool = True, hard_prune: bool = True) -> tuple[str, dict]:
        return _plan.target_device_map(
            self.to_target_plan(),
            exact_join_order=exact_join_order,
            hard_prune=hard_prune,
        )


def validate_discrete_plan(
    graph: QueryGraph,
    dplan: DiscretePlan,
    *,
    limits: DecodeLimits | None = DecodeLimits(),
    check_device_map: bool = True,
) -> list[str]:
    """按阶段 5 冻结宿主能力边界与语义规则校验离散二叉计划合法性。"""
    problems: list[str] = []
    for (_a, _b), jt in graph.join_types.items():
        if jt not in SUPPORTED_JOIN_TYPES:
            problems.append(f"unsupported-join-type:{jt}")
    if graph.outer_refs:
        problems.append("unsupported-outer-ref")
    if graph.subplan_relations:
        problems.append(f"unsupported-subplan:{','.join(str(i) for i in graph.subplan_relations)}")

    _ok_lim, lim_probs, _cands = check_decode_limits(graph, limits)
    problems.extend(lim_probs)
    if limits is not None and dplan.root.depth > limits.max_tree_depth:
        problems.append(f"depth-cap:{dplan.root.depth}>{limits.max_tree_depth}")
    if dplan.workers not in WORKER_CHOICES and dplan.workers != 1:
        problems.append(f"unsupported-workers:{dplan.workers}")

    alias_to_idx = graph._alias_to_idx
    seen_leaves: list[str] = []

    for node in dplan.root.iter_postorder():
        if node.is_leaf:
            if len(node.aliases) != 1 or node.aliases[0] not in alias_to_idx:
                problems.append(f"unknown-leaf:{node.aliases}")
                continue
            alias = node.aliases[0]
            seen_leaves.append(alias)
            if node.device not in DEVICES:
                problems.append(f"invalid-scan-device:{alias}:{node.device}")
            if node.device == "gpu" and not graph.can_scan_on_gpu(alias):
                problems.append(f"toast-gpu-scan-blocked:{alias}")
        else:
            assert node.outer is not None and node.inner is not None
            outer_mask = 0
            for a in node.outer.aliases:
                idx_a = alias_to_idx.get(a)
                if idx_a is not None:
                    outer_mask |= (1 << idx_a)
            inner_mask = 0
            for a in node.inner.aliases:
                idx_a = alias_to_idx.get(a)
                if idx_a is not None:
                    inner_mask |= (1 << idx_a)
            if outer_mask & inner_mask:
                problems.append(f"overlapping-join-inputs:{sorted(node.aliases)}")
            has_pred, has_eq = graph.has_pred_and_eq_between_masks(outer_mask, inner_mask)
            if not has_pred:
                problems.append(f"missing-predicate:{','.join(sorted(node.aliases))}")
            algo = node.algorithm
            if node.device == "gpu":
                if algo not in ENFORCEABLE_GPU_ALGOS:
                    problems.append(f"unsupported-algorithm:gpu:{algo}")
                if not has_eq:
                    problems.append(f"unsupported-gpu-nestloop:{','.join(sorted(node.aliases))}")
                # 阶段 5 实证宿主规则：GpuJoin 外侧不能是 CPU 多表连接子树；
                # 单表 CPU 扫描作为外侧仅支持串行两表内连接（CPU Outer Input）。
                if node.outer.device == "cpu":
                    if not node.outer.is_leaf:
                        problems.append(f"gpu-join-on-cpu-outer-subtree:{','.join(sorted(node.outer.aliases))}")
                    elif not graph.can_scan_on_gpu(node.outer.aliases[0]):
                        problems.append(f"gpu-join-on-toast-cpu-outer:{node.outer.aliases[0]}")
                    elif dplan.workers > 0 or not node.inner.is_leaf:
                        problems.append(f"gpu-join-on-cpu-outer:{','.join(sorted(node.outer.aliases))}")
                # PG-Strom 6.2 并行安全约束：w>0 时并行 GpuJoin 内侧子树不可嵌套 CPU Merge Join 或跨 Parallel Hash+GPU 混合子连接
                # （实机验证：内侧顶层为 CPU Indexed Nested Loop 且下方含 GpuJoin 时可稳定执行，仅禁 merge 与非 nestloop 的 CPU-GPU 混合内侧）
                if dplan.workers > 0 and not node.inner.is_leaf:
                    has_bad_inner = False
                    for sub in node.inner.iter_postorder():
                        if not sub.is_leaf and sub.device == "cpu" and sub.algorithm == "merge":
                            has_bad_inner = True
                            break
                        if (
                            not sub.is_leaf
                            and sub.device == "gpu"
                            and node.inner.device == "cpu"
                            and node.inner.algorithm != "nestloop"
                        ):
                            has_bad_inner = True
                            break
                    if has_bad_inner:
                        problems.append(f"parallel-gpu-join-unsafe-inner-subtree:{','.join(sorted(node.inner.aliases))}")
            elif node.device == "cpu":
                if algo not in ENFORCEABLE_CPU_ALGOS:
                    problems.append(f"unsupported-algorithm:cpu:{algo}")
                if algo == "hash" and not has_eq:
                    problems.append(f"hash-without-equality:{','.join(sorted(node.aliases))}")
            else:
                problems.append(f"invalid-join-device:{node.device}")

    if sorted(seen_leaves) != sorted(graph.relations):
        problems.append("incomplete-or-duplicate-relations")

    if dplan.preagg_device is not None:
        if dplan.preagg_device not in DEVICES:
            problems.append(f"invalid-preagg-device:{dplan.preagg_device}")
        elif dplan.preagg_device == "gpu":
            if not graph.gpu_preaggregation_allowed:
                problems.append("gpu-preagg-blocked-by-capability-mask")
            if dplan.root.device != "gpu":
                problems.append("gpu-preagg-requires-gpu-input")

    if not problems and check_device_map:
        try:
            dplan.to_device_map(exact_join_order=True, hard_prune=True)
        except ValueError as exc:
            problems.append(f"target-device-map-invalid:{exc}")

    return problems


@dataclass
class Solution:
    adjacency: np.ndarray
    device: np.ndarray          # shape (n,)：>0 表示 GPU（单表/关系扫描及默认连接设备）
    algo_gpu: np.ndarray        # shape (n, 2)：hash / nestloop
    algo_cpu: np.ndarray        # shape (n, 3)：hash / merge / nestloop
    direction: np.ndarray       # shape (n,)：>0 表示交换构建侧
    residency: np.ndarray       # shape (n,)：>0 表示缓存基表
    parallel: np.ndarray        # shape (2,)：WORKER_CHOICES=(0, 2)，也兼容旧 (3,)
    fusion: float = 0.0         # >0 表示开启融合（按融合边界）
    join_device: np.ndarray | None = None       # 可选：按连接合并步 pos=0..n-2 的设备 logits
    join_direction: np.ndarray | None = None    # 可选：按连接合并步 pos=0..n-2 的方向 logits
    join_algo_gpu: np.ndarray | None = None     # 可选：按连接合并步 pos=0..n-2 的 GPU 算法 logits
    join_algo_cpu: np.ndarray | None = None     # 可选：按连接合并步 pos=0..n-2 的 CPU 算法 logits
    preagg_device: float = -1.0                 # >0 表示请求 GPU 预聚合（受能力掩码门控）


def _kruskal(graph: QueryGraph, scores: np.ndarray) -> list[tuple[int, int]]:
    edges = []
    for i in range(graph.n):
        for j in range(i + 1, graph.n):
            if (i, j) in graph.predicates:
                edges.append((float(scores[i, j]), i, j))
    edges.sort(reverse=True)
    parent = list(range(graph.n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree = []
    for _score, i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            tree.append((i, j))
    return tree


def _dfs_order(graph: QueryGraph, tree: list[tuple[int, int]],
               device_scores: np.ndarray) -> list[int]:
    adj: dict[int, list[int]] = {i: [] for i in range(graph.n)}
    for i, j in tree:
        adj[i].append(j)
        adj[j].append(i)
    root = int(np.argmax(device_scores)) if graph.n else 0
    order: list[int] = []
    seen: set[int] = set()

    def visit(u: int) -> None:
        seen.add(u)
        order.append(u)
        for v in sorted(adj[u], key=lambda x: -device_scores[x]):
            if v not in seen:
                visit(v)

    visit(root)
    return order


def _decode_workers(parallel: np.ndarray) -> int:
    idx = int(np.argmax(np.asarray(parallel)))
    if idx < len(WORKER_CHOICES):
        return WORKER_CHOICES[idx]
    return WORKER_CHOICES[-1]


def worker_one_hot(workers: int) -> np.ndarray:
    """把 worker 数映射为 one-hot 向量。"""
    if workers not in WORKER_CHOICES:
        raise ValueError(f"不支持的并行度 {workers}，可选：{WORKER_CHOICES}")
    return np.eye(len(WORKER_CHOICES))[WORKER_CHOICES.index(workers)]


def project_solution(graph: QueryGraph, sol: Solution) -> Solution:
    """把连续解投影到合法离散空间，同时应用 TOAST 扫描与 GPU 预聚合能力掩码。"""
    adj = np.array(sol.adjacency, dtype=float, copy=True)
    if adj.ndim == 2:
        np.fill_diagonal(adj, 0.0)
    dev = np.where(np.asarray(sol.device) > 0, 1.0, -1.0)
    for i, alias in enumerate(graph.relations):
        if not graph.can_scan_on_gpu(alias):
            dev[i] = -1.0
    preagg = 1.0 if (sol.preagg_device > 0 and graph.gpu_preaggregation_allowed) else -1.0
    return Solution(
        adjacency=adj,
        device=dev,
        algo_gpu=np.tile(np.array([1.0, 0.0]), (graph.n, 1)),
        algo_cpu=np.tile(np.array([1.0, 0.0, 0.0]), (graph.n, 1)),
        direction=np.where(np.asarray(sol.direction) > 0, 1.0, -1.0),
        residency=np.where(np.asarray(sol.residency) > 0, 1.0, -1.0),
        parallel=worker_one_hot(_decode_workers(sol.parallel)),
        fusion=1.0 if sol.fusion > 0 else -1.0,
        join_device=None if sol.join_device is None else np.where(np.asarray(sol.join_device) > 0, 1.0, -1.0),
        preagg_device=preagg,
    )


def sample_tree(graph: QueryGraph, scores: np.ndarray, temperature: float = 1.0,
                rng: np.random.Generator | None = None) -> list[tuple[int, int]]:
    """按 Gumbel 扰动采样生成树；温度趋于 0 时收敛到最大生成树。"""
    rng = np.random.default_rng() if rng is None else rng
    noise = rng.gumbel(size=scores.shape)
    noise = 0.5 * (noise + noise.T)
    return _kruskal(graph, scores + temperature * noise)


def decode_binary_plan(
    graph: QueryGraph,
    sol: Solution,
    *,
    limits: DecodeLimits | None = DecodeLimits(),
    tree_style: str = "bushy",
    enforce_masks: bool = True,
    enforce_cache_mask: bool = False,
    order: list[int] | None = None,
    check_device_map: bool = True,
) -> DiscretePlan:
    """将连续/离散解解码为合法二叉连接树 DiscretePlan（支持单表、左深树与浓密树）。"""
    workers = _decode_workers(sol.parallel)
    residency = {}
    for i in range(graph.n):
        alias = graph.relations[i]
        want_cache = float(sol.residency[i]) > 0
        if enforce_cache_mask and not graph.can_cache_on_gpu(alias):
            want_cache = False
        residency[alias] = "cached" if want_cache else "host"

    def scan_device(i: int) -> str:
        alias = graph.relations[i]
        d = "gpu" if float(sol.device[i]) > 0 else "cpu"
        if enforce_masks and not graph.can_scan_on_gpu(alias):
            return "cpu"
        return d

    leaves = {
        i: JoinTreeNode(
            aliases=(graph.relations[i],),
            device=scan_device(i),
            rel_idx=i,
            residency=residency[graph.relations[i]],
        )
        for i in range(graph.n)
    }

    if graph.n == 0:
        raise ValueError("QueryGraph 不能为空")

    if graph.n == 1:
        root = leaves[0]
        preagg_dev: str | None = None
        if graph.has_aggregation:
            want_gpu = float(sol.preagg_device) > 0
            if enforce_masks and (not graph.gpu_preaggregation_allowed or root.device != "gpu"):
                want_gpu = False
            preagg_dev = "gpu" if want_gpu else "cpu"
        dplan = DiscretePlan(
            root=root,
            preagg_device=preagg_dev,
            workers=workers,
            residency=residency,
            tree_edges=(),
        )
        dplan.problems = validate_discrete_plan(
            graph, dplan, limits=limits, check_device_map=check_device_map,
        )
        dplan.legal = len(dplan.problems) == 0
        return dplan

    tree = _kruskal(graph, sol.adjacency)
    tree_edges_named = tuple((graph.relations[i], graph.relations[j]) for i, j in tree)

    def make_join(outer_node: JoinTreeNode, inner_node: JoinTreeNode,
                  anchor_idx: int, join_pos: int) -> JoinTreeNode:
        if sol.join_direction is not None and join_pos < len(sol.join_direction):
            swap = float(sol.join_direction[join_pos]) > 0
        else:
            swap = float(sol.direction[anchor_idx]) > 0
        if swap:
            outer_node, inner_node = inner_node, outer_node
        if sol.join_device is not None and join_pos < len(sol.join_device):
            want_gpu = float(sol.join_device[join_pos]) > 0
        else:
            want_gpu = float(sol.device[anchor_idx]) > 0
        # 宿主能力门控：若启用掩码且外侧不支持 GPU 连接（含 TOAST 禁 GPU 外侧表），自动降级为 CPU 连接
        if enforce_masks and want_gpu:
            if outer_node.device == "cpu":
                if (
                    not outer_node.is_leaf
                    or not graph.can_scan_on_gpu(outer_node.aliases[0])
                    or workers > 0
                    or not inner_node.is_leaf
                ):
                    want_gpu = False
            if workers > 0 and not inner_node.is_leaf:
                for sub in inner_node.iter_postorder():
                    if (not sub.is_leaf and sub.device == "cpu" and sub.algorithm == "merge") or (
                        not sub.is_leaf
                        and sub.device == "gpu"
                        and inner_node.device == "cpu"
                        and inner_node.algorithm != "nestloop"
                    ):
                        want_gpu = False
                        break
        jdev = "gpu" if want_gpu else "cpu"
        outer_set = {graph.alias_index(a) for a in outer_node.aliases}
        inner_set = {graph.alias_index(a) for a in inner_node.aliases}
        preds = tuple(graph.predicates_between(outer_set, inner_set))
        has_eq = any("=" in p for p in preds)

        if jdev == "gpu":
            g_logits = sol.join_algo_gpu[join_pos] if (sol.join_algo_gpu is not None and join_pos < len(sol.join_algo_gpu)) else sol.algo_gpu[anchor_idx]
            algo = GPU_ALGOS[int(np.argmax(g_logits))]
            if enforce_masks and algo not in ENFORCEABLE_GPU_ALGOS:
                algo = "hash" if has_eq else "nestloop"
        else:
            c_logits = sol.join_algo_cpu[join_pos] if (sol.join_algo_cpu is not None and join_pos < len(sol.join_algo_cpu)) else sol.algo_cpu[anchor_idx]
            algo = CPU_ALGOS[int(np.argmax(c_logits))]
            if enforce_masks and algo == "hash" and not has_eq:
                algo = "nestloop"

        return JoinTreeNode(
            aliases=tuple(sorted((*outer_node.aliases, *inner_node.aliases))),
            device=jdev,
            outer=outer_node,
            inner=inner_node,
            algorithm=algo,
            predicates=preds,
            join_type="inner",
            fused_with_outer=(jdev == "gpu" and outer_node.device == "gpu" and float(sol.fusion) >= 0.0),
            join_idx=join_pos,
            direction_swapped=swap,
        )

    if tree_style == "bushy" and order is None and len(tree) == graph.n - 1:
        # Kruskal 边权从大到小逐次合并连通分量，天然覆盖所有无笛卡尔积的左深与浓密二叉连接树
        parent = list(range(graph.n))
        comp_node: dict[int, JoinTreeNode] = dict(leaves)

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for pos, (u, v) in enumerate(tree):
            ru, rv = find(u), find(v)
            if ru == rv:
                continue
            nu, nv = comp_node[ru], comp_node[rv]
            # 稳定默认方向：行数多的一侧作外侧（探测侧），另一侧作内侧（构建侧）
            rows_u = sum(float(graph.rows.get(a, 1.0)) for a in nu.aliases)
            rows_v = sum(float(graph.rows.get(a, 1.0)) for a in nv.aliases)
            if rows_u >= rows_v:
                outer_n, inner_n, anchor = nu, nv, v
            else:
                outer_n, inner_n, anchor = nv, nu, u
            merged = make_join(outer_n, inner_n, anchor, pos)
            parent[rv] = ru
            comp_node[ru] = merged
        root = comp_node[find(0)]
    else:
        seq = list(order) if order is not None else _dfs_order(graph, tree, sol.device)
        if not seq:
            seq = list(range(graph.n))
        cur = leaves[seq[0]]
        for pos, rel in enumerate(seq[1:]):
            cur = make_join(cur, leaves[rel], rel, pos)
        root = cur

    preagg_dev = None
    if graph.has_aggregation:
        want_gpu = float(sol.preagg_device) > 0
        if enforce_masks and (not graph.gpu_preaggregation_allowed or root.device != "gpu"):
            want_gpu = False
        preagg_dev = "gpu" if want_gpu else "cpu"

    dplan = DiscretePlan(
        root=root,
        preagg_device=preagg_dev,
        workers=workers,
        residency=residency,
        tree_edges=tree_edges_named,
    )
    dplan.problems = validate_discrete_plan(
        graph, dplan, limits=limits, check_device_map=check_device_map,
    )
    dplan.legal = len(dplan.problems) == 0
    return dplan


def encode_target_plan(graph: QueryGraph, target_plan: dict[str, Any]) -> DiscretePlan:
    """将 ggqo.plan.v1 目标计划反向编码为 DiscretePlan（用于离散往返验证与编码测试）。"""
    if target_plan.get("schema") != "ggqo.plan.v1":
        raise ValueError("目标计划 schema 须为 ggqo.plan.v1")
    ops = target_plan.get("operators") or []
    workers = int(target_plan.get("workers", 0))
    alias_to_idx = {a: i for i, a in enumerate(graph.relations)}

    node_by_key: dict[tuple[str, ...], JoinTreeNode] = {}
    preagg_dev: str | None = None
    residency = {a: "host" for a in graph.relations}

    for op in ops:
        kind = op["kind"]
        if kind == "scan":
            alias = op["aliases"][0]
            if alias not in alias_to_idx:
                raise ValueError(f"目标计划包含未知表别名: {alias}")
            node_by_key[(alias,)] = JoinTreeNode(
                aliases=(alias,),
                device=op["device"],
                rel_idx=alias_to_idx[alias],
                residency="host",
            )
        elif kind == "join":
            sides = op.get("input_aliases")
            if not sides or len(sides) != 2:
                raise ValueError(f"连接算子缺少有序 input_aliases: {op}")
            lk = tuple(sorted(sides[0]))
            rk = tuple(sorted(sides[1]))
            if lk not in node_by_key or rk not in node_by_key:
                raise ValueError(f"连接算子引用了未先定义的子树: {lk} + {rk}")
            outer_n = node_by_key[lk]
            inner_n = node_by_key[rk]
            outer_idx = {alias_to_idx[a] for a in lk}
            inner_idx = {alias_to_idx[a] for a in rk}
            preds = tuple(graph.predicates_between(outer_idx, inner_idx))
            key = tuple(sorted((*lk, *rk)))
            node_by_key[key] = JoinTreeNode(
                aliases=key,
                device=op["device"],
                outer=outer_n,
                inner=inner_n,
                algorithm=op.get("algorithm", "hash"),
                predicates=preds,
                join_type="inner",
                fused_with_outer=(op["device"] == "gpu" and outer_n.device == "gpu"),
            )
        elif kind == "preagg":
            preagg_dev = op["device"]

    full_key = tuple(sorted(graph.relations))
    if full_key not in node_by_key:
        raise ValueError(f"目标计划未覆盖完整关系集合 {full_key}")
    dplan = DiscretePlan(
        root=node_by_key[full_key],
        preagg_device=preagg_dev,
        workers=workers,
        residency=residency,
    )
    dplan.problems = validate_discrete_plan(graph, dplan, limits=DecodeLimits())
    dplan.legal = len(dplan.problems) == 0
    return dplan


def encode_explain_plan(
    graph: QueryGraph,
    explain_plan: dict[str, Any],
    *,
    workers: int | None = None,
) -> DiscretePlan:
    """从真实 PostgreSQL EXPLAIN JSON 计划树直接提取并编码为 DiscretePlan。"""
    root_node = explain_plan["Plan"] if "Plan" in explain_plan else explain_plan
    lp = _plan.logical_plan(root_node)
    ops_clean: list[dict[str, Any]] = []
    for op in lp["operators"]:
        if op.get("scope"):
            continue
        kind = op["kind"]
        if kind == "scan":
            ops_clean.append({"kind": "scan", "aliases": list(op["aliases"]), "device": op["device"]})
        elif kind == "join":
            entry: dict[str, Any] = {
                "kind": "join",
                "aliases": list(op["aliases"]),
                "input_aliases": [list(s) for s in op["input_aliases"]],
                "device": op["device"],
                "algorithm": op.get("algorithm", "hash"),
            }
            if entry["algorithm"] == "hash":
                entry["build_aliases"] = list(op["input_aliases"][1])
            ops_clean.append(entry)
        elif kind == "preagg":
            ops_clean.append({"kind": "preagg", "aliases": list(op["aliases"]), "device": op["device"]})

    if workers is None:
        summary = _plan.summarize(root_node)
        workers = int(summary.get("workers_planned", 0))
        if workers not in WORKER_CHOICES:
            workers = 2 if workers > 0 else 0

    tp = {"schema": "ggqo.plan.v1", "operators": ops_clean, "workers": workers}
    return encode_target_plan(graph, tp)


def discrete_plan_to_solution(graph: QueryGraph, dplan: DiscretePlan) -> Solution:
    """将任意合法 DiscretePlan 反向编码为 Solution 离散边界点（满足编码->解码往返一致）。"""
    n = graph.n
    adj = np.full((n, n), -10.0, dtype=float)
    np.fill_diagonal(adj, 0.0)
    device = np.full(n, -1.0, dtype=float)
    algo_gpu = np.tile(np.array([1.0, 0.0]), (n, 1))
    algo_cpu = np.tile(np.array([1.0, 0.0, 0.0]), (n, 1))
    direction = np.full(n, -1.0, dtype=float)
    residency = np.full(n, -1.0, dtype=float)

    joins_post: list[JoinTreeNode] = []
    for node in dplan.root.iter_postorder():
        if node.is_leaf:
            assert node.rel_idx is not None
            device[node.rel_idx] = 1.0 if node.device == "gpu" else -1.0
            residency[node.rel_idx] = 1.0 if node.residency == "cached" else -1.0
        else:
            joins_post.append(node)

    n_joins = len(joins_post)
    join_dev = np.full(max(1, n_joins), -1.0, dtype=float)
    join_dir = np.full(max(1, n_joins), -1.0, dtype=float)
    join_ag = np.tile(np.array([1.0, 0.0]), (max(1, n_joins), 1))
    join_ac = np.tile(np.array([1.0, 0.0, 0.0]), (max(1, n_joins), 1))

    # 按后序合并先后分配递减边权，使 Kruskal 严格复现同一棵二叉连接树（左深或浓密）
    for pos, jnode in enumerate(joins_post):
        assert jnode.outer is not None and jnode.inner is not None
        outer_idx = [graph.alias_index(a) for a in jnode.outer.aliases]
        inner_idx = [graph.alias_index(a) for a in jnode.inner.aliases]
        weight = float(n_joins - pos)
        chosen_edge: tuple[int, int] | None = None
        for u in outer_idx:
            for v in inner_idx:
                if graph.edge_pred(u, v) is not None:
                    chosen_edge = (u, v) if u < v else (v, u)
                    break
            if chosen_edge is not None:
                break
        if chosen_edge is not None:
            u, v = chosen_edge
            adj[u, v] = adj[v, u] = weight
            # 与 decode_binary_plan 中 Kruskal 合并默认方向严格一致（nu 包含 u、nv 包含 v）
            u_in_outer = u in outer_idx
            nu_aliases = jnode.outer.aliases if u_in_outer else jnode.inner.aliases
            nv_aliases = jnode.inner.aliases if u_in_outer else jnode.outer.aliases
            rows_u = sum(float(graph.rows.get(a, 1.0)) for a in nu_aliases)
            rows_v = sum(float(graph.rows.get(a, 1.0)) for a in nv_aliases)
            default_outer_is_nu = (rows_u >= rows_v)
            need_swap = (default_outer_is_nu != u_in_outer)
            join_dir[pos] = 1.0 if need_swap else -1.0
            anchor = v if default_outer_is_nu else u
            direction[anchor] = join_dir[pos]
            if jnode.device == "gpu":
                ai = GPU_ALGOS.index(jnode.algorithm) if jnode.algorithm in GPU_ALGOS else 0
                join_ag[pos] = np.eye(len(GPU_ALGOS))[ai]
                algo_gpu[anchor] = join_ag[pos]
            else:
                ai = CPU_ALGOS.index(jnode.algorithm) if jnode.algorithm in CPU_ALGOS else 0
                join_ac[pos] = np.eye(len(CPU_ALGOS))[ai]
                algo_cpu[anchor] = join_ac[pos]
        join_dev[pos] = 1.0 if jnode.device == "gpu" else -1.0

    w = dplan.workers if dplan.workers in WORKER_CHOICES else (2 if dplan.workers > 0 else 0)
    return Solution(
        adjacency=adj,
        device=device,
        algo_gpu=algo_gpu,
        algo_cpu=algo_cpu,
        direction=direction,
        residency=residency,
        parallel=worker_one_hot(w),
        fusion=1.0,
        join_device=join_dev if n_joins else None,
        join_direction=join_dir if n_joins else None,
        join_algo_gpu=join_ag if n_joins else None,
        join_algo_cpu=join_ac if n_joins else None,
        preagg_device=1.0 if dplan.preagg_device == "gpu" else -1.0,
    )


def decode(graph: QueryGraph, sol: Solution, limits: DecodeLimits | None = None,
           order: list[int] | None = None) -> dict:
    """兼容旧调用方的左深计划解码，同时补充阶段 5 能力掩码校验与 ggqo.plan.v1 目标计划导出。"""
    problems: list[str] = []
    for (_a, _b), jt in graph.join_types.items():
        if jt not in SUPPORTED_JOIN_TYPES:
            problems.append(f"unsupported-join-type:{jt}")
    if graph.outer_refs:
        problems.append("unsupported-outer-ref")
    if graph.subplan_relations:
        problems.append(f"unsupported-subplan:{','.join(str(i) for i in graph.subplan_relations)}")

    _ok_lim, lim_probs, candidates = check_decode_limits(graph, limits)
    problems.extend(lim_probs)

    if graph.n == 1:
        alias = graph.relations[0]
        dev_name = "gpu" if float(sol.device[0]) > 0 else "cpu"
        if dev_name == "gpu" and not graph.can_scan_on_gpu(alias):
            problems.append(f"toast-gpu-scan-blocked:{alias}")
        cache_name = "cached" if float(sol.residency[0]) > 0 else "host"
        workers = _decode_workers(sol.parallel)
        preagg_dev = None
        if graph.has_aggregation:
            preagg_dev = "gpu" if (float(sol.preagg_device) > 0 and graph.gpu_preaggregation_allowed and dev_name == "gpu") else "cpu"
        dplan = DiscretePlan(
            root=JoinTreeNode(aliases=(alias,), device=dev_name, rel_idx=0, residency=cache_name),
            preagg_device=preagg_dev,
            workers=workers,
            residency={alias: cache_name},
            legal=(len(problems) == 0),
            problems=list(problems),
        )
        return {
            "order": [alias],
            "tree": [],
            "devices": {alias: dev_name},
            "residency": {alias: cache_name},
            "workers": workers,
            "fusion_relids": [1],
            "joins": [],
            "target_plan": dplan.to_target_plan() if not problems else None,
            "legal": not problems,
            "problems": problems,
            "candidates_estimate": candidates,
            "max_relations": limits.max_relations if limits else None,
            "max_candidates": limits.max_candidates if limits else None,
        }

    tree = _kruskal(graph, sol.adjacency)
    if len(tree) != graph.n - 1:
        problems.append("spanning-tree-not-connected")
    if order is None:
        order = _dfs_order(graph, tree, sol.device)
    else:
        order = list(order)
        if sorted(order) != list(range(graph.n)):
            problems.append("order-not-permutation")
    if len(order) != graph.n:
        problems.append("incomplete-order")

    dev = ["gpu" if float(sol.device[i]) > 0 else "cpu" for i in range(graph.n)]
    for i, d in enumerate(dev):
        if d == "gpu" and not graph.can_scan_on_gpu(graph.relations[i]):
            problems.append(f"toast-gpu-scan-blocked:{graph.relations[i]}")
    cache = ["cached" if float(sol.residency[i]) > 0 else "host" for i in range(graph.n)]
    workers = _decode_workers(sol.parallel)

    joins = []
    accumulated = [order[0]] if order else []
    accumulated_gpu = dev[order[0]] == "gpu" if order else False
    cur_node = JoinTreeNode(
        aliases=(graph.relations[order[0]],),
        device=dev[order[0]],
        rel_idx=order[0],
        residency=cache[order[0]],
    ) if order else None

    for pos, rel in enumerate(order[1:], start=1):
        inner = rel
        pred = None
        pred_key = None
        for prev in accumulated:
            pred = graph.edge_pred(prev, inner)
            if pred is not None:
                pred_key = tuple(sorted((prev, inner)))
                break
        if pred is None:
            problems.append(f"missing-predicate:{inner}")
            accumulated.append(inner)
            continue
        join_gpu = (
            float(sol.join_device[pos - 1]) > 0
            if (sol.join_device is not None and (pos - 1) < len(sol.join_device))
            else dev[inner] == "gpu"
        )
        if join_gpu and not accumulated_gpu:
            if not (len(accumulated) == 1 and workers == 0):
                problems.append(f"gpu-join-on-cpu-outer:{inner}")
        swap = float(sol.direction[inner]) > 0
        join_type = graph.join_types.get(pred_key, "inner")
        if swap and join_type == "left":
            problems.append(f"left-join-swap:{graph.relations[inner]}")
        build = "inner" if swap else "outer"
        if join_gpu:
            choice = GPU_ALGOS[int(np.argmax(sol.algo_gpu[inner]))]
            if choice not in ENFORCEABLE_GPU_ALGOS:
                problems.append(f"unsupported-algorithm:gpu:{choice}")
            if "=" not in pred:
                problems.append(f"unsupported-gpu-nestloop:{inner}")
                algo = "nestloop"
            else:
                algo = "hash"
        else:
            choice = CPU_ALGOS[int(np.argmax(sol.algo_cpu[inner]))]
            if choice not in ENFORCEABLE_CPU_ALGOS:
                problems.append(f"unsupported-algorithm:cpu:{choice}")
            if choice == "hash" and "=" not in pred:
                problems.append(f"hash-without-equality:{inner}")
            algo = choice
        if swap and not accumulated_gpu and join_gpu:
            problems.append(f"swap-on-cpu-subtree:{inner}")
        joins.append({"pos": pos, "inner": graph.relations[inner],
                      "predicate": pred, "join_type": join_type,
                      "device": "gpu" if join_gpu else "cpu",
                      "algorithm": algo, "build": build})
        if cur_node is not None:
            inner_leaf = JoinTreeNode(
                aliases=(graph.relations[inner],),
                device=dev[inner],
                rel_idx=inner,
                residency=cache[inner],
            )
            outer_side, inner_side = (inner_leaf, cur_node) if swap else (cur_node, inner_leaf)
            cur_node = JoinTreeNode(
                aliases=tuple(sorted((*outer_side.aliases, *inner_side.aliases))),
                device="gpu" if join_gpu else "cpu",
                outer=outer_side,
                inner=inner_side,
                algorithm=algo,
                predicates=(pred,),
                join_type=join_type,
            )
        accumulated.append(inner)
        accumulated_gpu = join_gpu

    target_plan = None
    if not problems and cur_node is not None:
        preagg_dev = None
        if graph.has_aggregation:
            preagg_dev = (
                "gpu"
                if (float(sol.preagg_device) > 0 and graph.gpu_preaggregation_allowed and cur_node.device == "gpu")
                else "cpu"
            )
        dplan = DiscretePlan(
            root=cur_node,
            preagg_device=preagg_dev,
            workers=workers,
            residency={graph.relations[i]: cache[i] for i in range(graph.n)},
        )
        target_plan = dplan.to_target_plan()

    return {
        "order": [graph.relations[i] for i in order],
        "tree": [(graph.relations[i], graph.relations[j]) for i, j in tree],
        "devices": {graph.relations[i]: dev[i] for i in range(graph.n)},
        "residency": {graph.relations[i]: cache[i] for i in range(graph.n)},
        "workers": workers,
        "fusion_relids": [i + 1 for i in range(graph.n)],
        "joins": joins,
        "target_plan": target_plan,
        "legal": not problems,
        "problems": problems,
        "candidates_estimate": candidates,
        "max_relations": limits.max_relations if limits else None,
        "max_candidates": limits.max_candidates if limits else None,
    }


def one_hot_tree(graph: QueryGraph, edges: list[tuple[int, int]]) -> np.ndarray:
    """把指定生成树的边设为 1，其余为 0。"""
    mat = np.zeros((graph.n, graph.n), dtype=float)
    for i, j in edges:
        mat[i, j] = mat[j, i] = 1.0
    return mat


# =============================================================================
# 阶段 8 步骤 8.2：PyTorch 联合连续松弛参数层（§4.2–§4.9）与合法单步扰动集 V
# =============================================================================


def spanning_tree_edge_marginals(
    n: int,
    edges: list[tuple[int, int]],
    edge_logits: torch.Tensor,
    temperature: float = 1.0,
    *,
    incidence_b: torch.Tensor | None = None,
    edge_u: torch.Tensor | None = None,
    edge_v: torch.Tensor | None = None,
) -> torch.Tensor:
    """利用 Kirchhoff 矩阵-树定理计算连接图每条边属于生成树的精确可微边缘概率 p_e(s)。

    数学性质：
    - 对任意连通无向图，每条边 p_e in (0, 1] 且 sum_e p_e == n - 1；
    - 桥边（如树形查询图的所有边）恒满足 p_e == 1；
    - 环中竞争边随 edge_logits 增大单调上升，对 edge_logits 处处可导。
    """
    m = len(edges)
    if n <= 1 or m == 0:
        return torch.zeros((m,), dtype=edge_logits.dtype, device=edge_logits.device)

    # 树形查询图（无环，m == n - 1）：每条边均为桥边，边缘概率精确恒为 1，梯度精确为 0
    if m == n - 1:
        return torch.ones((m,), dtype=edge_logits.dtype, device=edge_logits.device) + 0.0 * edge_logits

    tau = max(float(temperature), 1e-3)
    dev = edge_logits.device
    # 在 float64 中用关联矩阵 B 一次性构造拉普拉斯矩阵 L = B diag(w) B^T，消除 Python 逐边循环
    s64 = (edge_logits.to(dtype=torch.float64) / tau).clamp(-12.0, 12.0)
    w = torch.exp(s64)
    if incidence_b is None or incidence_b.device != dev:
        b_mat = torch.zeros((n, m), dtype=torch.float64, device=dev)
        u_idx = torch.tensor([u for u, _v in edges], dtype=torch.long, device=dev)
        v_idx = torch.tensor([v for _u, v in edges], dtype=torch.long, device=dev)
        cols = torch.arange(m, dtype=torch.long, device=dev)
        b_mat[u_idx, cols] = 1.0
        b_mat[v_idx, cols] = -1.0
    else:
        b_mat = incidence_b
        u_idx = edge_u if edge_u is not None else torch.tensor([u for u, _v in edges], dtype=torch.long, device=dev)
        v_idx = edge_v if edge_v is not None else torch.tensor([v for _u, v in edges], dtype=torch.long, device=dev)

    # 直接计算降阶拉普拉斯余子式 minor = B[1:] @ diag(w) @ B[1:]^T
    b_sub = b_mat[1:, :]
    minor = (b_sub * w.unsqueeze(0)) @ b_sub.transpose(0, 1)
    eye = torch.eye(n - 1, dtype=torch.float64, device=dev)
    inv_minor = torch.linalg.solve(minor + 1e-12 * eye, eye)
    green = torch.zeros((n, n), dtype=torch.float64, device=dev)
    green[1:, 1:] = inv_minor

    r_eff = green[u_idx, u_idx] + green[v_idx, v_idx] - 2.0 * green[u_idx, v_idx]
    return (w * r_eff).clamp(0.0, 1.0).to(dtype=edge_logits.dtype)


class ContinuousPlanState(nn.Module):
    """§4.8 联合连续表示 φ = (s_e, p^{G/C}, b, q, r, f, w) 的 PyTorch 可导参数状态。

    内置阶段 5 能力掩码缓冲区：
    - scan_gpu_mask：TOAST 禁 GPU 表（如 movie_info）在扫描设备概率上硬置零；
    - preagg_gpu_mask：能力掩码禁 GPU 预聚合的查询在预聚合设备概率上硬置零；
    - gpu_algo_mask：开源臂下 GPU 侧连接算法门控为 {hash}（GPU 无 merge）。
    """

    def __init__(
        self,
        graph: QueryGraph,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.graph = graph
        self.n = graph.n
        self.edges: list[tuple[int, int]] = sorted(graph.predicates.keys())
        self.m = len(self.edges)
        self.n_joins = max(0, self.n - 1)
        self.edge_index_map: dict[tuple[int, int], int] = {e: k for k, e in enumerate(self.edges)}

        dev = torch.device(device)
        self.edge_logits = nn.Parameter(torch.zeros((self.m,), dtype=dtype, device=dev))
        self.scan_device_logits = nn.Parameter(torch.zeros((self.n,), dtype=dtype, device=dev))
        self.join_device_logits = nn.Parameter(torch.zeros((self.n_joins,), dtype=dtype, device=dev))
        self.join_algo_gpu_logits = nn.Parameter(torch.zeros((self.n_joins, len(GPU_ALGOS)), dtype=dtype, device=dev))
        self.join_algo_cpu_logits = nn.Parameter(torch.zeros((self.n_joins, len(CPU_ALGOS)), dtype=dtype, device=dev))
        self.join_direction_logits = nn.Parameter(torch.zeros((self.n_joins,), dtype=dtype, device=dev))
        self.residency_logits = nn.Parameter(torch.full((self.n,), -2.0, dtype=dtype, device=dev))
        self.fusion_logits = nn.Parameter(torch.full((self.n_joins,), 2.0, dtype=dtype, device=dev))
        self.preagg_device_logit = nn.Parameter(torch.zeros((), dtype=dtype, device=dev))
        self.parallel_logits = nn.Parameter(torch.zeros((len(WORKER_CHOICES),), dtype=dtype, device=dev))

        scan_mask = [1.0 if graph.can_scan_on_gpu(a) else 0.0 for a in graph.relations]
        self.register_buffer("scan_gpu_mask", torch.tensor(scan_mask, dtype=dtype, device=dev))
        cache_mask = [1.0 if graph.can_cache_on_gpu(a) else 0.0 for a in graph.relations]
        self.register_buffer("residency_cache_mask", torch.tensor(cache_mask, dtype=dtype, device=dev))
        self.register_buffer(
            "preagg_gpu_mask",
            torch.tensor(1.0 if graph.gpu_preaggregation_allowed else 0.0, dtype=dtype, device=dev),
        )
        # 开源臂 GPU 连接算法掩码：仅允许 hash（索引 0）；nestloop（索引 1）仅作无等值键回退
        self.register_buffer("gpu_algo_mask", torch.tensor([1.0, 0.0], dtype=dtype, device=dev))
        self.register_buffer(
            "worker_values",
            torch.tensor([float(w) for w in WORKER_CHOICES], dtype=dtype, device=dev),
        )
        # 预缓存关联矩阵与边端点索引，供 Kirchhoff Matrix-Tree 向量化求解复用
        b_mat = torch.zeros((self.n, self.m), dtype=torch.float64, device=dev)
        u_idx = torch.tensor([u for u, _v in self.edges], dtype=torch.long, device=dev) if self.m > 0 else torch.zeros((0,), dtype=torch.long, device=dev)
        v_idx = torch.tensor([v for _u, v in self.edges], dtype=torch.long, device=dev) if self.m > 0 else torch.zeros((0,), dtype=torch.long, device=dev)
        if self.m > 0:
            cols = torch.arange(self.m, dtype=torch.long, device=dev)
            b_mat[u_idx, cols] = 1.0
            b_mat[v_idx, cols] = -1.0
        self.register_buffer("_incidence_b", b_mat, persistent=False)
        self.register_buffer("_edge_u", u_idx, persistent=False)
        self.register_buffer("_edge_v", v_idx, persistent=False)

    @classmethod
    def from_discrete_plan(
        cls,
        graph: QueryGraph,
        dplan: DiscretePlan,
        *,
        logit_scale: float = 4.0,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> "ContinuousPlanState":
        """用合法离散计划热启动连续状态，验证边界点与解码一致性。"""
        sol = discrete_plan_to_solution(graph, dplan)
        st = cls(graph, dtype=dtype, device=device)
        with torch.no_grad():
            for k, (u, v) in enumerate(st.edges):
                val = float(sol.adjacency[u, v])
                st.edge_logits[k] = val if val > 0 else -logit_scale
            for i in range(st.n):
                st.scan_device_logits[i] = logit_scale if sol.device[i] > 0 else -logit_scale
                st.residency_logits[i] = logit_scale if sol.residency[i] > 0 else -logit_scale
            for j in range(st.n_joins):
                jdev = float(sol.join_device[j]) if sol.join_device is not None else -1.0
                jdir = float(sol.join_direction[j]) if sol.join_direction is not None else -1.0
                st.join_device_logits[j] = logit_scale if jdev > 0 else -logit_scale
                st.join_direction_logits[j] = logit_scale if jdir > 0 else -logit_scale
                st.fusion_logits[j] = logit_scale if sol.fusion >= 0 else -logit_scale
                if sol.join_algo_gpu is not None:
                    ag = int(np.argmax(sol.join_algo_gpu[j]))
                    st.join_algo_gpu_logits[j].fill_(-logit_scale)
                    st.join_algo_gpu_logits[j, ag] = logit_scale
                if sol.join_algo_cpu is not None:
                    ac = int(np.argmax(sol.join_algo_cpu[j]))
                    st.join_algo_cpu_logits[j].fill_(-logit_scale)
                    st.join_algo_cpu_logits[j, ac] = logit_scale
            st.preagg_device_logit.fill_(logit_scale if sol.preagg_device > 0 else -logit_scale)
            w_idx = int(np.argmax(sol.parallel))
            st.parallel_logits.fill_(-logit_scale)
            st.parallel_logits[min(w_idx, len(WORKER_CHOICES) - 1)] = logit_scale
        return st

    def _hard_tree_edge_mask(
        self,
        temperature: float = 1.0,
        sample: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[list[tuple[int, int]], torch.Tensor]:
        """用 Kruskal（或 Gumbel-Kruskal）解码精确无环生成树及其 0/1 边掩码。"""
        mat = np.full((self.n, self.n), -1e9, dtype=float)
        np.fill_diagonal(mat, 0.0)
        el_np = self.edge_logits.detach().cpu().numpy()
        for k, (u, v) in enumerate(self.edges):
            mat[u, v] = mat[v, u] = float(el_np[k])
        tree = sample_tree(self.graph, mat, temperature=temperature, rng=rng) if sample else _kruskal(self.graph, mat)
        tree_set = {tuple(sorted(e)) for e in tree}
        mask = torch.tensor(
            [1.0 if e in tree_set else 0.0 for e in self.edges],
            dtype=self.edge_logits.dtype,
            device=self.edge_logits.device,
        )
        return tree, mask

    def relaxed(
        self,
        *,
        temperature: float = 1.0,
        sample: bool = False,
        rng: np.random.Generator | None = None,
        need_tree_mask: bool = True,
    ) -> dict[str, Any]:
        """计算全部 7 组可微松弛概率、设备门控算法混合分布及 Straight-Through 生成树掩码。"""
        tau = max(float(temperature), 1e-3)
        edge_probs = spanning_tree_edge_marginals(
            self.n, self.edges, self.edge_logits, temperature=tau,
            incidence_b=self._incidence_b, edge_u=self._edge_u, edge_v=self._edge_v,
        )
        if need_tree_mask:
            tree_edges, hard_mask = self._hard_tree_edge_mask(temperature=tau, sample=sample, rng=rng)
            # Straight-Through 估计器：前向精确无环 0/1，反向梯度来自 Kirchhoff Matrix-Tree 边缘概率
            st_edge_mask = hard_mask + (edge_probs - edge_probs.detach())
        else:
            tree_edges = []
            st_edge_mask = edge_probs

        scan_q = torch.sigmoid(self.scan_device_logits / tau) * self.scan_gpu_mask
        join_q = torch.sigmoid(self.join_device_logits / tau)
        join_b = torch.sigmoid(self.join_direction_logits / tau)
        residency_r = torch.sigmoid(self.residency_logits / tau) * self.residency_cache_mask
        fusion_f = torch.sigmoid(self.fusion_logits / tau)
        preagg_q = torch.sigmoid(self.preagg_device_logit / tau) * self.preagg_gpu_mask
        parallel_probs = F.softmax(self.parallel_logits / tau, dim=-1)
        expected_workers = torch.sum(parallel_probs * self.worker_values)

        if self.n_joins > 0:
            algo_cpu_probs = F.softmax(self.join_algo_cpu_logits / tau, dim=-1)
            if need_tree_mask:
                # 设备门控算法分布（§4.3）：GPU 上 merge 恒为 0，开源臂 GPU 上强制 hash
                masked_gpu_logits = self.join_algo_gpu_logits / tau + torch.where(
                    self.gpu_algo_mask > 0.5,
                    torch.zeros_like(self.gpu_algo_mask),
                    torch.full_like(self.gpu_algo_mask, -1e9),
                )
                algo_gpu_probs = F.softmax(masked_gpu_logits, dim=-1)
                # 统一三算法空间 ALL_ALGOS = ("hash", "merge", "nestloop")
                q_col = join_q.unsqueeze(-1)
                p_hash = q_col * algo_gpu_probs[:, 0:1] + (1.0 - q_col) * algo_cpu_probs[:, 0:1]
                p_merge = (1.0 - q_col) * algo_cpu_probs[:, 1:2]
                p_nest = q_col * algo_gpu_probs[:, 1:2] + (1.0 - q_col) * algo_cpu_probs[:, 2:3]
                algo_mixture = torch.cat([p_hash, p_merge, p_nest], dim=-1)
            else:
                algo_gpu_probs = None
                algo_mixture = None
        else:
            algo_gpu_probs = torch.zeros((0, len(GPU_ALGOS)), dtype=scan_q.dtype, device=scan_q.device)
            algo_cpu_probs = torch.zeros((0, len(CPU_ALGOS)), dtype=scan_q.dtype, device=scan_q.device)
            algo_mixture = torch.zeros((0, len(ALL_ALGOS)), dtype=scan_q.dtype, device=scan_q.device)

        return {
            "edge_probs": edge_probs,
            "st_edge_mask": st_edge_mask,
            "tree_edges": tree_edges,
            "scan_q": scan_q,
            "join_q": join_q,
            "algo_gpu_probs": algo_gpu_probs,
            "algo_cpu_probs": algo_cpu_probs,
            "algo_mixture": algo_mixture,
            "join_b": join_b,
            "residency_r": residency_r,
            "fusion_f": fusion_f,
            "preagg_q": preagg_q,
            "parallel_probs": parallel_probs,
            "expected_workers": expected_workers,
        }

    def to_solution(
        self,
        *,
        temperature: float = 1.0,
        sample: bool = False,
        rng: np.random.Generator | None = None,
    ) -> Solution:
        """导出当前参数对应的 Solution（可选 Gumbel 温度采样）。"""
        adj = np.full((self.n, self.n), -1e6, dtype=float)
        np.fill_diagonal(adj, 0.0)
        el = self.edge_logits.detach().cpu().numpy()
        if sample:
            g_rng = np.random.default_rng() if rng is None else rng
            noise = g_rng.gumbel(size=(self.m,))
            el = el + float(temperature) * noise
        for k, (u, v) in enumerate(self.edges):
            adj[u, v] = adj[v, u] = float(el[k])

        scan_dev = self.scan_device_logits.detach().cpu().numpy().astype(float)
        res = self.residency_logits.detach().cpu().numpy().astype(float)
        par = self.parallel_logits.detach().cpu().numpy().astype(float)
        jdev = self.join_device_logits.detach().cpu().numpy().astype(float) if self.n_joins else None
        jdir = self.join_direction_logits.detach().cpu().numpy().astype(float) if self.n_joins else None
        jag = self.join_algo_gpu_logits.detach().cpu().numpy().astype(float) if self.n_joins else None
        jac = self.join_algo_cpu_logits.detach().cpu().numpy().astype(float) if self.n_joins else None
        fus = float(self.fusion_logits.detach().mean().item()) if self.n_joins else 0.0
        preagg = float(self.preagg_device_logit.detach().item())

        return Solution(
            adjacency=adj,
            device=scan_dev,
            algo_gpu=np.tile(np.array([1.0, 0.0]), (self.n, 1)),
            algo_cpu=np.tile(np.array([1.0, 0.0, 0.0]), (self.n, 1)),
            direction=np.full(self.n, -1.0, dtype=float),
            residency=res,
            parallel=par,
            fusion=fus,
            join_device=jdev,
            join_direction=jdir,
            join_algo_gpu=jag,
            join_algo_cpu=jac,
            preagg_device=preagg,
        )

    def decode(
        self,
        *,
        limits: DecodeLimits | None = DecodeLimits(),
        tree_style: str = "bushy",
        enforce_masks: bool = True,
        enforce_cache_mask: bool = True,
        temperature: float = 1.0,
        sample: bool = False,
        rng: np.random.Generator | None = None,
    ) -> DiscretePlan:
        """将当前连续状态解码为宿主可执行 DiscretePlan。"""
        sol = self.to_solution(temperature=temperature, sample=sample, rng=rng)
        return decode_binary_plan(
            self.graph,
            sol,
            limits=limits,
            tree_style=tree_style,
            enforce_masks=enforce_masks,
            enforce_cache_mask=enforce_cache_mask,
        )


def _clone_tree(node: JoinTreeNode) -> JoinTreeNode:
    return JoinTreeNode(
        aliases=node.aliases,
        device=node.device,
        rel_idx=node.rel_idx,
        residency=node.residency,
        outer=None if node.outer is None else _clone_tree(node.outer),
        inner=None if node.inner is None else _clone_tree(node.inner),
        algorithm=node.algorithm,
        predicates=node.predicates,
        join_type=node.join_type,
        fused_with_outer=node.fused_with_outer,
        join_idx=node.join_idx,
        direction_swapped=node.direction_swapped,
    )


def legal_perturbations(
    graph: QueryGraph,
    dplan: DiscretePlan,
    *,
    limits: DecodeLimits | None = DecodeLimits(),
    respect_cache_mask: bool = False,
) -> dict[str, Any]:
    """枚举当前合法计划的合法单步扰动集 V（§4.8，含设备维覆盖率统计）。

    变量块：
    - device_flip：单算子（扫描/连接/预聚合）CPU <-> GPU 翻转；
    - join_move：连接方向互换、CPU 算法切换、环上单条生成树边替换；
    - residency_flip：单基表 GPU-Cache 开关切换；
    - parallel_flip：并行度 0 <-> 2 切换。
    """
    neighbors: list[dict[str, Any]] = []
    seen_targets: set[str] = set()

    def _fast_sig(cand: DiscretePlan) -> tuple:
        def _nsig(nd: JoinTreeNode) -> tuple:
            if nd.is_leaf:
                return (nd.aliases, nd.device, nd.residency)
            assert nd.outer is not None and nd.inner is not None
            return (nd.aliases, nd.device, nd.algorithm, nd.fused_with_outer, _nsig(nd.outer), _nsig(nd.inner))
        return (_nsig(cand.root), cand.preagg_device, cand.workers, round(cand.pinned_threshold_mib, 2))

    def try_add(block: str, name: str, cand: DiscretePlan) -> bool:
        cand.problems = validate_discrete_plan(graph, cand, limits=limits, check_device_map=False)
        cand.legal = len(cand.problems) == 0
        if not cand.legal:
            return False
        sig = _fast_sig(cand)
        if sig in seen_targets:
            return False
        seen_targets.add(sig)
        neighbors.append({"block": block, "name": name, "plan": cand})
        return True

    nodes_count = sum(1 for _ in dplan.root.iter_postorder())
    total_device_dims = nodes_count + (1 if dplan.preagg_device is not None else 0)
    legal_device_flips = 0

    # 1. device_flip: scan / join / preagg
    for idx in range(nodes_count):
        cand_root = _clone_tree(dplan.root)
        target_node = list(cand_root.iter_postorder())[idx]
        old_dev = target_node.device
        new_dev = "cpu" if old_dev == "gpu" else "gpu"
        target_node.device = new_dev
        if not target_node.is_leaf and new_dev == "gpu":
            target_node.algorithm = "hash"
        cand = DiscretePlan(
            root=cand_root,
            preagg_device=dplan.preagg_device,
            workers=dplan.workers,
            residency=dict(dplan.residency),
            pinned_threshold_mib=dplan.pinned_threshold_mib,
        )
        label = f"{'scan' if target_node.is_leaf else 'join'}:{','.join(target_node.aliases)}->{new_dev}"
        if try_add("device_flip", label, cand):
            legal_device_flips += 1

    if dplan.preagg_device is not None:
        new_p = "cpu" if dplan.preagg_device == "gpu" else "gpu"
        cand = DiscretePlan(
            root=_clone_tree(dplan.root),
            preagg_device=new_p,
            workers=dplan.workers,
            residency=dict(dplan.residency),
            pinned_threshold_mib=dplan.pinned_threshold_mib,
        )
        if try_add("device_flip", f"preagg->{new_p}", cand):
            legal_device_flips += 1

    # 2. join_move: build-side swap + CPU algorithm switch + cycle edge swap
    for idx in range(nodes_count):
        orig_node = list(dplan.root.iter_postorder())[idx]
        if orig_node.is_leaf:
            continue
        # Direction swap
        cand_root = _clone_tree(dplan.root)
        jnode = list(cand_root.iter_postorder())[idx]
        jnode.outer, jnode.inner = jnode.inner, jnode.outer
        cand = DiscretePlan(
            root=cand_root,
            preagg_device=dplan.preagg_device,
            workers=dplan.workers,
            residency=dict(dplan.residency),
            pinned_threshold_mib=dplan.pinned_threshold_mib,
        )
        try_add("join_move", f"swap:{','.join(jnode.aliases)}", cand)

        # CPU algorithm switch
        if orig_node.device == "cpu":
            for alt_algo in ENFORCEABLE_CPU_ALGOS:
                if alt_algo == orig_node.algorithm:
                    continue
                cand_root2 = _clone_tree(dplan.root)
                jnode2 = list(cand_root2.iter_postorder())[idx]
                jnode2.algorithm = alt_algo
                cand2 = DiscretePlan(
                    root=cand_root2,
                    preagg_device=dplan.preagg_device,
                    workers=dplan.workers,
                    residency=dict(dplan.residency),
                    pinned_threshold_mib=dplan.pinned_threshold_mib,
                )
                try_add("join_move", f"algo:{','.join(jnode2.aliases)}->{alt_algo}", cand2)

        # Coupled device+algorithm move: switch indexed inner leaf to CPU Index Nested Loop directly
        if orig_node.inner is not None and orig_node.inner.is_leaf and orig_node.inner.rel_idx is not None:
            outer_idxs = [graph.alias_index(a) for a in orig_node.outer.aliases]
            if graph.inner_leaf_has_index(outer_idxs, orig_node.inner.rel_idx) and not (
                orig_node.device == "cpu" and orig_node.algorithm == "nestloop" and orig_node.inner.device == "cpu"
            ):
                cand_root3 = _clone_tree(dplan.root)
                jnode3 = list(cand_root3.iter_postorder())[idx]
                jnode3.device = "cpu"
                jnode3.algorithm = "nestloop"
                jnode3.fused_with_outer = False
                assert jnode3.inner is not None
                jnode3.inner.device = "cpu"
                cand3 = DiscretePlan(
                    root=cand_root3,
                    preagg_device=dplan.preagg_device,
                    workers=dplan.workers,
                    residency=dict(dplan.residency),
                    pinned_threshold_mib=dplan.pinned_threshold_mib,
                )
                try_add("join_move", f"idx_nl:{','.join(jnode3.aliases)}", cand3)

        # Coupled device move: promote a CPU join and its eligible outer spine to fused GPU hash join
        if orig_node.device == "cpu":
            cand_root4 = _clone_tree(dplan.root)
            jnode4 = list(cand_root4.iter_postorder())[idx]
            cur_s: JoinTreeNode | None = jnode4
            ok_spine = True
            while cur_s is not None:
                if cur_s.is_leaf:
                    if not graph.can_scan_on_gpu(cur_s.aliases[0]):
                        ok_spine = False
                        break
                    cur_s.device = "gpu"
                    cur_s = None
                else:
                    cur_s.device = "gpu"
                    cur_s.algorithm = "hash"
                    cur_s.fused_with_outer = True
                    cur_s = cur_s.outer
            if ok_spine:
                cand4 = DiscretePlan(
                    root=cand_root4,
                    preagg_device=dplan.preagg_device,
                    workers=dplan.workers,
                    residency=dict(dplan.residency),
                    pinned_threshold_mib=dplan.pinned_threshold_mib,
                )
                try_add("device_flip", f"gpu_spine:{','.join(jnode4.aliases)}", cand4)

            # Coupled swap+GPU move: swap outer/inner when inner spine can run on GPU, avoiding CPU-outer blockage
            cand_root5 = _clone_tree(dplan.root)
            jnode5 = list(cand_root5.iter_postorder())[idx]
            jnode5.outer, jnode5.inner = jnode5.inner, jnode5.outer
            cur_s5: JoinTreeNode | None = jnode5
            ok_s5 = True
            while cur_s5 is not None:
                if cur_s5.is_leaf:
                    if not graph.can_scan_on_gpu(cur_s5.aliases[0]):
                        ok_s5 = False
                        break
                    cur_s5.device = "gpu"
                    cur_s5 = None
                else:
                    cur_s5.device = "gpu"
                    cur_s5.algorithm = "hash"
                    cur_s5.fused_with_outer = True
                    cur_s5 = cur_s5.outer
            if ok_s5:
                cand5 = DiscretePlan(
                    root=cand_root5,
                    preagg_device=dplan.preagg_device,
                    workers=dplan.workers,
                    residency=dict(dplan.residency),
                    pinned_threshold_mib=dplan.pinned_threshold_mib,
                )
                try_add("join_move", f"swap_gpu:{','.join(jnode5.aliases)}", cand5)

    # Spanning-tree edge promotion & priority swaps (covers both cyclic swaps & acyclic join rotations)
    base_sol = discrete_plan_to_solution(graph, dplan)
    all_edges = sorted(graph.predicates.keys())
    if graph.n >= 3:
        # 1) Promote any edge (cyclic non-tree edge or lower-priority tree edge) to highest Kruskal priority
        max_w = max((float(base_sol.adjacency[u, v]) for u, v in all_edges), default=float(graph.n))
        for u, v in all_edges:
            if float(base_sol.adjacency[u, v]) < max_w - 1e-6:
                alt_adj = base_sol.adjacency.copy()
                alt_adj[u, v] = alt_adj[v, u] = max_w + 1.0
                alt_sol = Solution(
                    adjacency=alt_adj,
                    device=base_sol.device.copy(),
                    algo_gpu=base_sol.algo_gpu.copy(),
                    algo_cpu=base_sol.algo_cpu.copy(),
                    direction=base_sol.direction.copy(),
                    residency=base_sol.residency.copy(),
                    parallel=base_sol.parallel.copy(),
                    fusion=base_sol.fusion,
                    join_device=None if base_sol.join_device is None else base_sol.join_device.copy(),
                    join_direction=None if base_sol.join_direction is None else base_sol.join_direction.copy(),
                    join_algo_gpu=None if base_sol.join_algo_gpu is None else base_sol.join_algo_gpu.copy(),
                    join_algo_cpu=None if base_sol.join_algo_cpu is None else base_sol.join_algo_cpu.copy(),
                    preagg_device=base_sol.preagg_device,
                )
                cand_tree = decode_binary_plan(
                    graph, alt_sol, limits=limits, tree_style="bushy",
                    enforce_masks=True, enforce_cache_mask=respect_cache_mask,
                    check_device_map=False,
                )
                try_add("join_move", f"tree_edge:{graph.relations[u]}-{graph.relations[v]}", cand_tree)
        # 2) Swap priorities of adjacent active tree edges (associativity rotation)
        active_edges = sorted(
            [(float(base_sol.adjacency[u, v]), u, v) for u, v in all_edges if base_sol.adjacency[u, v] > 0],
            reverse=True,
        )
        for idx_a in range(len(active_edges) - 1):
            w1, u1, v1 = active_edges[idx_a]
            w2, u2, v2 = active_edges[idx_a + 1]
            alt_adj = base_sol.adjacency.copy()
            alt_adj[u1, v1] = alt_adj[v1, u1] = w2
            alt_adj[u2, v2] = alt_adj[v2, u2] = w1
            alt_sol = Solution(
                adjacency=alt_adj,
                device=base_sol.device.copy(),
                algo_gpu=base_sol.algo_gpu.copy(),
                algo_cpu=base_sol.algo_cpu.copy(),
                direction=base_sol.direction.copy(),
                residency=base_sol.residency.copy(),
                parallel=base_sol.parallel.copy(),
                fusion=base_sol.fusion,
                join_device=None if base_sol.join_device is None else base_sol.join_device.copy(),
                join_direction=None if base_sol.join_direction is None else base_sol.join_direction.copy(),
                join_algo_gpu=None if base_sol.join_algo_gpu is None else base_sol.join_algo_gpu.copy(),
                join_algo_cpu=None if base_sol.join_algo_cpu is None else base_sol.join_algo_cpu.copy(),
                preagg_device=base_sol.preagg_device,
            )
            cand_rot = decode_binary_plan(
                graph, alt_sol, limits=limits, tree_style="bushy",
                enforce_masks=True, enforce_cache_mask=respect_cache_mask,
                check_device_map=False,
            )
            try_add(
                "join_move",
                f"rotate:{graph.relations[u1]}-{graph.relations[v1]}<->{graph.relations[u2]}-{graph.relations[v2]}",
                cand_rot,
            )

    # 3. residency_flip: per base table
    for alias in graph.relations:
        if respect_cache_mask and not graph.can_cache_on_gpu(alias):
            continue
        new_res = dict(dplan.residency)
        new_res[alias] = "host" if new_res.get(alias, "host") == "cached" else "cached"
        cand_root = _clone_tree(dplan.root)
        for leaf in cand_root.iter_postorder():
            if leaf.is_leaf and leaf.aliases[0] == alias:
                leaf.residency = new_res[alias]
        cand = DiscretePlan(
            root=cand_root,
            preagg_device=dplan.preagg_device,
            workers=dplan.workers,
            residency=new_res,
            pinned_threshold_mib=dplan.pinned_threshold_mib,
        )
        try_add("residency_flip", f"cache:{alias}->{new_res[alias]}", cand)

    # 4. parallel_flip: workers choices
    for alt_w in WORKER_CHOICES:
        if alt_w == dplan.workers:
            continue
        cand = DiscretePlan(
            root=_clone_tree(dplan.root),
            preagg_device=dplan.preagg_device,
            workers=alt_w,
            residency=dict(dplan.residency),
            pinned_threshold_mib=dplan.pinned_threshold_mib,
        )
        try_add("parallel_flip", f"workers->{alt_w}", cand)

    return {
        "neighbors": neighbors,
        "count": len(neighbors),
        "device_dims": total_device_dims,
        "legal_device_flips": legal_device_flips,
        "device_coverage": (legal_device_flips / total_device_dims) if total_device_dims else 0.0,
    }
