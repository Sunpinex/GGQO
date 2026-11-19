# -*- coding: utf-8 -*-
"""阶段 8：联合连续表示与合法解码。

连续变量：
- adjacency：关系图上的对称软邻接分数，决定生成树与连接顺序；
- device：每个关系上的设备 logits（CPU / GPU）；
- algo：每个连接在设备门控候选集上的算法 logits；
- direction：每个连接构建侧选择；
- residency：基表缓存开关；
- parallel：串行或两个 worker。

解码：最大生成树 -> 深度优先顺序 -> 左深连接计划 -> 合法性检查。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DEVICES = ("cpu", "gpu")
GPU_ALGOS = ("hash", "nestloop")
CPU_ALGOS = ("hash", "merge", "nestloop")
WORKER_CHOICES = (0, 2, 4)
SUPPORTED_JOIN_TYPES = ("inner", "left")
ENFORCEABLE_GPU_ALGOS = ("hash",)
ENFORCEABLE_CPU_ALGOS = ("hash",)


@dataclass
class DecodeLimits:
    max_relations: int = 12
    max_candidates: int = 100000



@dataclass
class QueryGraph:
    relations: list[str]
    predicates: dict[tuple[int, int], str]
    rows: dict[str, int] = field(default_factory=dict)
    join_types: dict[tuple[int, int], str] = field(default_factory=dict)
    outer_refs: list[int] = field(default_factory=list)
    subplan_relations: list[int] = field(default_factory=list)

    def __post_init__(self):
        self.predicates = {tuple(sorted(k)): v for k, v in self.predicates.items()}
        self.join_types = {tuple(sorted(k)): v for k, v in self.join_types.items()}
        for key in self.predicates:
            self.join_types.setdefault(key, "inner")

    @property
    def n(self) -> int:
        return len(self.relations)

    def edge_pred(self, a: int, b: int) -> str | None:
        return self.predicates.get(tuple(sorted((a, b))))


@dataclass
class Solution:
    adjacency: np.ndarray
    device: np.ndarray          # shape (n,)：>0 表示 GPU
    algo_gpu: np.ndarray        # shape (n, 2)：hash / nestloop
    algo_cpu: np.ndarray        # shape (n, 3)：hash / merge / nestloop
    direction: np.ndarray       # shape (n,)：>0 表示交换构建侧
    residency: np.ndarray       # shape (n,)：>0 表示缓存基表
    parallel: np.ndarray        # shape (2,) 或 (3,)：串行 / 两 worker / 四 worker
    fusion: float = 0.0         # >0 表示开启融合（按融合边界）


def _kruskal(graph: QueryGraph, scores: np.ndarray) -> list[tuple[int, int]]:
    edges = []
    for i in range(graph.n):
        for j in range(i + 1, graph.n):
            if (i, j) in graph.predicates:
                edges.append((float(scores[i, j]), i, j))
    edges.sort(reverse=True)
    parent = list(range(graph.n))

    def find(x):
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
    adj = {i: [] for i in range(graph.n)}
    for i, j in tree:
        adj[i].append(j)
        adj[j].append(i)
    root = int(np.argmax(device_scores)) if graph.n else 0
    order, seen = [], set()

    def visit(u):
        seen.add(u)
        order.append(u)
        for v in sorted(adj[u], key=lambda x: -device_scores[x]):
            if v not in seen:
                visit(v)

    visit(root)
    return order


def worker_one_hot(workers: int) -> np.ndarray:
    """把 worker 数映射为 one-hot 向量；旧脚本传入的二元向量仍按 argmax 解码。"""
    return np.eye(len(WORKER_CHOICES))[WORKER_CHOICES.index(workers)]


def project_solution(graph: QueryGraph, sol: Solution) -> Solution:
    """把连续解投影到合法离散空间：阈值化设备/驻留/并行，算法固定哈希，方向固定内侧。"""
    adj = np.array(sol.adjacency, dtype=float, copy=True)
    np.fill_diagonal(adj, 0.0)
    return Solution(
        adjacency=adj,
        device=np.where(np.asarray(sol.device) > 0, 1.0, -1.0),
        algo_gpu=np.tile(np.array([1.0, 0.0]), (graph.n, 1)),
        algo_cpu=np.tile(np.array([1.0, 0.0, 0.0]), (graph.n, 1)),
        direction=np.zeros(graph.n),
        residency=np.where(np.asarray(sol.residency) > 0, 1.0, -1.0),
        parallel=np.eye(len(WORKER_CHOICES))[int(np.argmax(sol.parallel))],
    )


def sample_tree(graph: QueryGraph, scores: np.ndarray, temperature: float = 1.0,
                rng: np.random.Generator | None = None) -> list[tuple[int, int]]:
    """按 Gumbel 扰动采样生成树；温度趋于 0 时收敛到最大生成树。"""
    rng = np.random.default_rng() if rng is None else rng
    noise = rng.gumbel(size=scores.shape)
    return _kruskal(graph, scores + temperature * noise)


def decode(graph: QueryGraph, sol: Solution, limits: DecodeLimits | None = None,
           order: list[int] | None = None) -> dict:
    """解码为左深连接计划，并返回合法性检查结果。

    order 非空时按给定顺序构造计划（升序启发式），否则按生成树深度优先取序。
    """
    problems: list[str] = []
    for (_a, _b), jt in graph.join_types.items():
        if jt not in SUPPORTED_JOIN_TYPES:
            problems.append(f"unsupported-join-type:{jt}")
    if graph.outer_refs:
        problems.append("unsupported-outer-ref")
    if graph.subplan_relations:
        problems.append(f"unsupported-subplan:{','.join(str(i) for i in graph.subplan_relations)}")
    candidates = 1 if graph.n < 2 else graph.n ** (graph.n - 2)
    if limits is not None:
        if graph.n > limits.max_relations:
            problems.append(f"relation-cap:{graph.n}>{limits.max_relations}")
        if candidates > limits.max_candidates:
            problems.append(f"candidate-cap:{candidates}>{limits.max_candidates}")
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

    dev = ["gpu" if sol.device[i] > 0 else "cpu" for i in range(graph.n)]
    cache = ["cached" if sol.residency[i] > 0 else "host" for i in range(graph.n)]
    workers = WORKER_CHOICES[int(np.argmax(sol.parallel))]

    joins = []
    accumulated = [order[0]] if order else []
    accumulated_gpu = dev[order[0]] == "gpu" if order else False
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
        join_gpu = dev[inner] == "gpu"
        if join_gpu and not accumulated_gpu:
            problems.append(f"gpu-join-on-cpu-outer:{inner}")
        swap = sol.direction[inner] > 0
        join_type = graph.join_types.get(pred_key, "inner")
        if swap and join_type == "left":
            problems.append(f"left-join-swap:{graph.relations[inner]}")
        # 实测口径：默认由左侧累积子树构建，交换后由新加入的内表构建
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
            if "=" not in pred:
                problems.append(f"hash-without-equality:{inner}")
            algo = "hash"
        if swap and not accumulated_gpu:
            problems.append(f"swap-on-cpu-subtree:{inner}")
        joins.append({"pos": pos, "inner": graph.relations[inner],
                      "predicate": pred, "join_type": join_type,
                      "device": "gpu" if join_gpu else "cpu",
                      "algorithm": algo, "build": build})
        accumulated.append(inner)
        accumulated_gpu = join_gpu

    return {
        "order": [graph.relations[i] for i in order],
        "tree": [(graph.relations[i], graph.relations[j]) for i, j in tree],
        "devices": {graph.relations[i]: dev[i] for i in range(graph.n)},
        "residency": {graph.relations[i]: cache[i] for i in range(graph.n)},
        "workers": workers,
        "fusion_relids": [i + 1 for i in range(graph.n)],
        "joins": joins,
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
