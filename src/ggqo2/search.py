# -*- coding: utf-8 -*-
"""阶段 9：联合搜索器。

在阶段 8 的连续表示上搜索设备、连接结构、驻留与并行度；
用阶段 7 代价模型与阶段 8 估计器评分，离散化解码后返回计划描述。
"""
from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass

import numpy as np

from . import estimator
from .costmodel import PARALLEL, join_ms, scan_ms
from .representation import (DecodeLimits, QueryGraph, Solution, _dfs_order,
                             decode, project_solution, sample_tree)

CPU_JOIN_FACTOR = 2.38      # 阶段 8 实测：CPU 连接 2327.2 ms 对 GPU 976.4 ms
CACHE_FACTOR = 0.298        # 阶段 6 缓存因子
LIMITS = DecodeLimits(max_relations=12, max_candidates=100000)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def _parallel_factor(workers: int) -> float:
    if workers <= 0:
        return 1.0
    return 1.0 + PARALLEL["A"] * (1.0 - math.exp(-PARALLEL["b"] * workers))


def _scan_cost(rows: float, gpu_prob: float, cache: bool) -> float:
    gpu = scan_ms("gpu", rows)
    cpu = scan_ms("cpu", rows)
    if cache:
        gpu *= CACHE_FACTOR
    return gpu_prob * gpu + (1.0 - gpu_prob) * cpu


def _join_cost(rows: float, gpu_prob: float) -> float:
    gpu = join_ms(max(1.0, rows) * 32)
    cpu = CPU_JOIN_FACTOR * gpu
    return gpu_prob * gpu + (1.0 - gpu_prob) * cpu


def score_order(graph, order, device_probs, cache_prob, workers, rows, widths,
                params, relaxed=False):
    """按给定顺序、设备概率、缓存概率与 worker 数计算估计耗时。"""
    total = 0.0
    cur_rows = float(rows[graph.relations[order[0]]])
    total += _scan_cost(cur_rows, device_probs[order[0]], cache_prob if relaxed else cache_prob > 0.5)
    for pos in range(1, len(order)):
        rel = order[pos]
        total += _scan_cost(float(rows[graph.relations[rel]]),
                            device_probs[rel], cache_prob if relaxed else cache_prob > 0.5)
        rec = {"join_type": "Hash Join",
               "left_card": cur_rows,
               "right_card": float(rows[graph.relations[rel]]),
               "equality": 1,
               "left_width": widths[graph.relations[order[pos - 1]]],
               "right_width": widths[graph.relations[rel]]}
        cur_rows = max(1.0, estimator.predict_rows(params, rec))
        total += _join_cost(cur_rows, device_probs[rel])
    return total / _parallel_factor(workers)


def plan_cost(graph, sol: Solution, rows, widths, params, relaxed=False):
    desc = decode(graph, sol, LIMITS)
    if not desc["legal"]:
        return math.inf, desc
    order = [graph.relations.index(r) for r in desc["order"]]
    soft = np.array([_sigmoid(float(x)) for x in sol.device])
    cache_p = _sigmoid(float(sol.residency[0]))
    workers = (0, 2)[int(np.argmax(sol.parallel))]
    cost = score_order(graph, order, soft, cache_p, workers, rows, widths, params,
                       relaxed=relaxed)
    return cost, desc


def random_solution(graph, rng: random.Random) -> Solution:
    adj = np.zeros((graph.n, graph.n))
    for i in range(graph.n):
        for j in range(i + 1, graph.n):
            if graph.edge_pred(i, j):
                adj[i, j] = adj[j, i] = rng.uniform(0.0, 1.0)
    return Solution(
        adjacency=adj,
        device=np.array([rng.gauss(0.0, 1.0) for _ in range(graph.n)]),
        algo_gpu=np.tile([1.0, 0.0], (graph.n, 1)),
        algo_cpu=np.tile([1.0, 0.0, 0.0], (graph.n, 1)),
        direction=np.zeros(graph.n),
        residency=np.full(graph.n, rng.gauss(0.0, 1.0)),
        parallel=np.array([0.0, 1.0]) if rng.random() < 0.5 else np.array([1.0, 0.0]),
    )


def perturb(graph, sol: Solution, rng: random.Random) -> Solution:
    adj = sol.adjacency.copy()
    device = sol.device.copy()
    residency = sol.residency.copy()
    parallel = sol.parallel.copy()
    move = rng.randrange(4)
    edges = [(i, j) for i in range(graph.n) for j in range(i + 1, graph.n)
             if graph.edge_pred(i, j)]
    if move == 0 and edges:
        i, j = rng.choice(edges)
        adj[i, j] = adj[j, i] = adj[i, j] + rng.gauss(0.0, 0.5)
    elif move == 1:
        i = rng.randrange(graph.n)
        device[i] += rng.gauss(0.0, 0.7)
    elif move == 2:
        residency[:] += rng.gauss(0.0, 0.7)
    else:
        parallel[0] += rng.gauss(0.0, 0.7)
    return Solution(adj, device, sol.algo_gpu, sol.algo_cpu, sol.direction,
                    residency, parallel)


@dataclass
class SearchResult:
    solution: Solution
    cost: float
    relaxed_cost: float
    descriptor: dict
    stats: dict
    trace: list


def search(graph, rows, widths, params, budget=240, restarts=2, seed=0) -> SearchResult:
    rng = random.Random(seed)
    best = None
    best_cost = math.inf
    stats = {"candidates": 0, "rejected": 0}
    trace = []
    for _restart in range(restarts):
        sol = random_solution(graph, rng)
        cur_cost, cur_desc = plan_cost(graph, sol, rows, widths, params)
        while math.isinf(cur_cost):
            stats["rejected"] += 1
            sol = random_solution(graph, rng)
            cur_cost, cur_desc = plan_cost(graph, sol, rows, widths, params)
        temperature = 1.0
        for step in range(budget):
            cand = perturb(graph, sol, rng)
            cost, desc = plan_cost(graph, cand, rows, widths, params)
            stats["candidates"] += 1
            if math.isinf(cost):
                stats["rejected"] += 1
            elif cost < cur_cost or rng.random() < math.exp(-(cost - cur_cost) / max(temperature, 1e-9)):
                sol, cur_cost, cur_desc = cand, cost, desc
            if cost < best_cost:
                best, best_cost = cand, cost
            temperature *= 0.995
            if step % 20 == 0:
                trace.append({"restart": _restart, "step": step,
                              "best_cost": round(best_cost, 2)})
    best_relaxed, _ = plan_cost(graph, best, rows, widths, params, relaxed=True)
    desc = decode(graph, best, LIMITS)
    return SearchResult(best, best_cost, best_relaxed, desc, stats, trace)


def smooth_cost_grad(graph, order, device_logits, cache_logit, workers,
                     rows, widths, params):
    """固定顺序下，对设备 logits 与缓存 logit 求平滑代价及梯度。"""
    n = graph.n
    p = np.array([_sigmoid(float(x)) for x in device_logits])
    pc = _sigmoid(float(cache_logit))
    cache_mult = pc * CACHE_FACTOR + (1.0 - pc)
    cost = 0.0
    grad = np.zeros(n)
    gcache = 0.0

    def scan_terms(i, card):
        nonlocal cost, gcache
        gpu = scan_ms("gpu", card) * cache_mult
        cpu = scan_ms("cpu", card)
        cost += p[i] * gpu + (1.0 - p[i]) * cpu
        grad[i] += (gpu - cpu) * p[i] * (1.0 - p[i])
        gcache += p[i] * scan_ms("gpu", card) * (CACHE_FACTOR - 1.0) * pc * (1.0 - pc)

    cur = float(rows[graph.relations[order[0]]])
    scan_terms(order[0], cur)
    for pos in range(1, len(order)):
        rel = order[pos]
        scan_terms(rel, float(rows[graph.relations[rel]]))
        rec = {"join_type": "Hash Join", "left_card": cur,
               "right_card": float(rows[graph.relations[rel]]), "equality": 1,
               "left_width": widths[graph.relations[order[pos - 1]]],
               "right_width": widths[graph.relations[rel]]}
        cur = max(1.0, estimator.predict_rows(params, rec))
        gpu = join_ms(cur * 32)
        cpu = CPU_JOIN_FACTOR * gpu
        cost += p[rel] * gpu + (1.0 - p[rel]) * cpu
        grad[rel] += (gpu - cpu) * p[rel] * (1.0 - p[rel])

    factor = _parallel_factor(workers)
    return cost / factor, grad / factor, gcache / factor


def gradient_device(graph, rows, widths, params, steps=200, lr=1.0, seed=0):
    """梯度下降后离散化，再做设备与缓存的局部翻转。"""
    n = graph.n
    order = list(range(n))
    device = np.zeros(n)
    cache = 0.0
    for _ in range(steps):
        cost, grad, gcache = smooth_cost_grad(graph, order, device, cache, 2,
                                              rows, widths, params)
        device -= lr * grad
        cache -= lr * gcache
        device = np.clip(device, -20.0, 20.0)
        cache = float(np.clip(cache, -20.0, 20.0))
    relaxed, _, _ = smooth_cost_grad(graph, order, device, cache, 2,
                                     rows, widths, params)
    # 显式投影：连续解映射到合法离散空间
    projected = project_solution(graph, Solution(
        adjacency=np.zeros((n, n)),
        device=device,
        algo_gpu=np.tile(np.array([1.0, 0.0]), (n, 1)),
        algo_cpu=np.tile(np.array([1.0, 0.0, 0.0]), (n, 1)),
        direction=np.zeros(n),
        residency=np.full(n, cache),
        parallel=np.array([0.0, 1.0]),
    ))
    mask = [bool(x > 0) for x in projected.device]
    cache_on = bool(projected.residency[0] > 0)
    workers = 2
    best = (search_choice(graph, order, mask, cache_on, workers,
                          rows, widths, params), mask, cache_on, workers)
    improved = True
    while improved:
        improved = False
        for i in range(n):
            cand = list(mask)
            cand[i] = not cand[i]
            cost = search_choice(graph, order, cand, cache_on, workers,
                                 rows, widths, params)
            if cost < best[0]:
                mask, best, improved = cand, (cost, cand, cache_on, workers), True
        for c in (True, False):
            cost = search_choice(graph, order, mask, c, workers, rows, widths, params)
            if cost < best[0]:
                cache_on, best, improved = c, (cost, mask, c, workers), True
        for w in (0, 2):
            cost = search_choice(graph, order, mask, cache_on, w, rows, widths, params)
            if cost < best[0]:
                workers, best, improved = w, (cost, mask, cache_on, w), True
    return {"mask": best[1], "cache": best[2], "workers": best[3],
            "discrete_cost": best[0], "relaxed_cost": relaxed,
            "gap": relaxed / best[0] - 1.0}


def search_choice(graph, order, mask, cache, workers, rows, widths, params):
    probs = np.array([1.0 if m else 0.0 for m in mask])
    return score_order(graph, order, probs, 1.0 if cache else 0.0, workers,
                       rows, widths, params)


def enumerate_choice(graph, rows, widths, params):
    """固定升序顺序下，设备、缓存、并行度的穷举最优。"""
    order = list(range(graph.n))
    best = (math.inf, None)
    for bits in itertools.product([False, True], repeat=graph.n):
        for cache in (False, True):
            for workers in (0, 2):
                cost = search_choice(graph, order, list(bits), cache, workers,
                                     rows, widths, params)
                if cost < best[0]:
                    best = (cost, {"mask": list(bits), "cache": cache,
                                   "workers": workers})
    return best



def score_breakdown(graph, order, device_probs, cache_prob, workers,
                    rows, widths, params):
    """分解：构建侧字节、探测行数与中间结果规模。"""
    total = 0.0
    probe_rows = 0.0
    max_inter = 0.0
    sum_inter = 0.0
    cache_on = cache_prob > 0.5
    cur = float(rows[graph.relations[order[0]]])
    total += _scan_cost(cur, device_probs[order[0]], cache_on)
    for pos in range(1, len(order)):
        rel = order[pos]
        total += _scan_cost(float(rows[graph.relations[rel]]),
                            device_probs[rel], cache_on)
        build_bytes = float(rows[graph.relations[rel]]) * float(widths[graph.relations[rel]])
        gpu = join_ms(build_bytes)
        cpu = CPU_JOIN_FACTOR * gpu
        total += device_probs[rel] * gpu + (1.0 - device_probs[rel]) * cpu
        probe_rows += cur
        max_inter = max(max_inter, cur)
        sum_inter += cur
        rec = {"join_type": "Hash Join", "left_card": cur,
               "right_card": float(rows[graph.relations[rel]]), "equality": 1,
               "left_width": widths[graph.relations[order[pos - 1]]],
               "right_width": widths[graph.relations[rel]]}
        cur = max(1.0, estimator.predict_rows(params, rec))
    factor = _parallel_factor(workers)
    return {"cost": total / factor, "probe_rows": probe_rows / factor,
            "final_rows": cur, "max_inter": max_inter / factor,
            "sum_inter": sum_inter / factor}


def joint_search(graph, rows, widths, params, iters=80, temp=1.0, lr=0.5, seed=0):
    """联合搜索原型：结构按温度采样，设备与驻留同步做梯度更新。"""
    rng = np.random.default_rng(seed)
    adj = np.full((graph.n, graph.n), 0.5)
    for i in range(graph.n):
        for j in range(i + 1, graph.n):
            if graph.edge_pred(i, j):
                adj[i, j] = adj[j, i] = 0.5
    device = np.zeros(graph.n)
    cache = 0.0
    best_cost = math.inf
    best_sol = None
    best_desc = None
    relaxed = None
    smooth_sum = 0.0
    smooth_n = 0
    for t in range(iters):
        temperature = max(0.1, temp * (1.0 - t / iters))
        tree = sample_tree(graph, adj, temperature, rng)
        order = _dfs_order(graph, tree, np.ones(graph.n))
        if len(order) != graph.n:
            continue
        cost, grad, gcache = smooth_cost_grad(graph, order, device, cache, 2,
                                              rows, widths, params)
        smooth_sum += cost
        smooth_n += 1
        device -= lr * grad
        cache -= lr * gcache
        device = np.clip(device, -20.0, 20.0)
        cache = float(np.clip(cache, -20.0, 20.0))
        # 结构强化：对采样树做小幅加权
        for i, j in tree:
            adj[i, j] = adj[j, i] = min(3.0, adj[i, j] + 0.02)
        # 离散化该结构并评分
        tree_adj = np.zeros((graph.n, graph.n))
        for i, j in tree:
            tree_adj[i, j] = tree_adj[j, i] = 1.0
        sol = Solution(
            adjacency=tree_adj,
            device=np.where(device > 0, 1.0, -1.0),
            algo_gpu=np.tile([1.0, 0.0], (graph.n, 1)),
            algo_cpu=np.tile([1.0, 0.0, 0.0], (graph.n, 1)),
            direction=np.zeros(graph.n),
            residency=np.full(graph.n, cache),
            parallel=np.array([0.0, 1.0]),
        )
        dcost, desc = plan_cost(graph, sol, rows, widths, params)
        if math.isinf(dcost):
            sol = Solution(
                adjacency=tree_adj,
                device=np.ones(graph.n),
                algo_gpu=np.tile([1.0, 0.0], (graph.n, 1)),
                algo_cpu=np.tile([1.0, 0.0, 0.0], (graph.n, 1)),
                direction=np.zeros(graph.n),
                residency=np.full(graph.n, 1.0),
                parallel=np.array([0.0, 1.0]),
            )
            dcost, desc = plan_cost(graph, sol, rows, widths, params)
        if dcost < best_cost:
            best_cost, best_sol, best_desc = dcost, sol, desc
            relaxed = cost
    if best_sol is None:
        adj_chain = np.zeros((graph.n, graph.n))
        for i in range(graph.n - 1):
            adj_chain[i, i + 1] = adj_chain[i + 1, i] = 1.0
        best_sol = Solution(
            adjacency=adj_chain,
            device=np.ones(graph.n),
            algo_gpu=np.tile([1.0, 0.0], (graph.n, 1)),
            algo_cpu=np.tile([1.0, 0.0, 0.0], (graph.n, 1)),
            direction=np.zeros(graph.n),
            residency=np.ones(graph.n),
            parallel=np.array([0.0, 1.0]),
        )
        best_desc = decode(graph, best_sol, LIMITS)
    order_idx = [graph.relations.index(r) for r in best_desc["order"]]
    probs = np.array([1.0 if best_desc["devices"][r] == "gpu" else 0.0
                      for r in graph.relations])
    workers = (0, 2)[int(np.argmax(best_sol.parallel))]
    best_cost = score_order(graph, order_idx, probs, 1.0 if best_sol.residency[0] > 0 else 0.0,
                            workers, rows, widths, params)
    if relaxed is None or not math.isfinite(relaxed):
        relaxed = best_cost
    if smooth_n:
        relaxed = smooth_sum / smooth_n
    return {"solution": best_sol, "descriptor": best_desc,
            "discrete_cost": best_cost,
            "relaxed_cost": relaxed,
            "gap": (relaxed / best_cost - 1.0) if relaxed else None,
            "iterations": iters}


def enumerate_orders(graph):
    orders = []

    def rec(order, used):
        if len(order) == graph.n:
            orders.append(order)
            return
        for v in range(graph.n):
            if v in used:
                continue
            if any(graph.edge_pred(v, u) for u in order):
                rec(order + [v], used | {v})

    for start in range(graph.n):
        rec([start], {start})
    return orders


def exhaustive(graph, rows, widths, params):
    """小图穷举：顺序、设备、缓存、并行度的全部组合。"""
    best = math.inf
    best_desc = None
    count = 0
    for order in enumerate_orders(graph):
        for bits in itertools.product([0.0, 1.0], repeat=graph.n):
            for cache in (0.0, 1.0):
                for workers in (0, 2):
                    count += 1
                    cost = score_order(graph, order, np.array(bits), cache, workers,
                                       rows, widths, params)
                    if cost < best:
                        best = cost
                        best_desc = {"order": [graph.relations[i] for i in order],
                                     "devices": [("gpu" if b > 0.5 else "cpu") for b in bits],
                                     "cache": bool(cache), "workers": workers}
    return best, count, best_desc
