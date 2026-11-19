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
from .costmodel import FUSION_FACTOR, PARALLEL, PINNED, join_ms, pinned_plan, scan_ms
from .representation import (WORKER_CHOICES, DecodeLimits, QueryGraph, Solution,
                             _dfs_order, decode, project_solution, sample_tree,
                             worker_one_hot)

CPU_JOIN_FACTOR = 2.38      # 阶段 8 实测：CPU 连接 2327.2 ms 对 GPU 976.4 ms
CACHE_FACTOR = 0.298        # 阶段 6 缓存因子
LIMITS = DecodeLimits(max_relations=12, max_candidates=100000)
N_GPUS = 4                  # 已校验 GPU 数，Pinned 分区数上限
INTERMEDIATE_WIDTH = 32.0   # 中间结果每行字节，沿用原连接代价的 32 字节约定


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def _parallel_factor(workers: int) -> float:
    if workers <= 0:
        return 1.0
    return 1.0 + PARALLEL["A"] * (1.0 - math.exp(-PARALLEL["b"] * workers))


def _scan_cost(rows: float, gpu_prob: float, cache: bool, factor: float = 1.0) -> float:
    """扫描代价：GPU 串行，CPU 按并行因子折算，与 costmodel.scan_ms 口径一致。"""
    gpu = scan_ms("gpu", rows)
    cpu = scan_ms("cpu", rows)
    if cache:
        gpu *= CACHE_FACTOR
    return gpu_prob * gpu + (1.0 - gpu_prob) * cpu / factor


def _join_cost(build_bytes: float, gpu_prob: float, factor: float = 1.0) -> float:
    """连接代价按构建侧字节计价；GPU 部分不随 worker 加速。"""
    gpu = join_ms(max(1.0, build_bytes))
    cpu = CPU_JOIN_FACTOR * gpu
    return gpu_prob * gpu + (1.0 - gpu_prob) * cpu / factor


def score_order(graph, order, device_probs, cache_prob, workers, rows, widths,
                params, relaxed=False, direction=None, pinned_mib=0.0):
    """按顺序、设备概率、缓存概率、并行度、构建侧与 Pinned 阈值估算耗时。

    构建侧口径按实测：默认由左侧累积子树构建（按 32 字节/行估计），交换后由新
    加入的内表构建（行数乘宽度）。Pinned 触发后按重扫次数乘以外表扫描耗时；
    当前分区上限等于 GPU 数 4，重扫次数恒为 1，该项在现值下为零。
    """
    total = 0.0
    factor = _parallel_factor(workers)
    cache_on = cache_prob if relaxed else cache_prob > 0.5
    first = order[0]
    cur_rows = float(rows[graph.relations[first]])
    outer_scan = _scan_cost(cur_rows, device_probs[first], cache_on, factor)
    total += outer_scan
    builds = []
    for pos in range(1, len(order)):
        rel = order[pos]
        card = float(rows[graph.relations[rel]])
        total += _scan_cost(card, device_probs[rel], cache_on, factor)
        swap = bool(direction[rel] > 0) if direction is not None else False
        build = (max(1.0, card) * float(widths[graph.relations[rel]]) if swap
                 else max(1.0, cur_rows) * INTERMEDIATE_WIDTH)
        builds.append((build, outer_scan))
        rec = {"join_type": "Hash Join",
               "left_card": cur_rows,
               "right_card": card,
               "equality": 1,
               "left_width": widths[graph.relations[order[pos - 1]]],
               "right_width": widths[graph.relations[rel]]}
        cur_rows = max(1.0, estimator.predict_rows(params, rec))
        total += _join_cost(build, device_probs[rel], factor)
        outer_scan += _scan_cost(card, device_probs[rel], cache_on, factor)
    if pinned_mib > 0 and builds:
        build, outer_ms = max(builds, key=lambda item: item[0])
        info = pinned_plan(build, pinned_mib, PINNED["min_partition_mib"], N_GPUS)
        if info["triggered"]:
            total += (info["rescans"] - 1) * outer_ms
    return total


def _last_join_cost(graph, order, device_probs, cache_prob, workers, rows, widths,
                    params):
    """最后一个连接（紧邻融合边界）的代价：构建工作集与跨界传输，只计一次。"""
    factor = _parallel_factor(workers)
    cache_on = cache_prob > 0.5
    cur = float(rows[graph.relations[order[0]]])
    last = 0.0
    for pos in range(1, len(order)):
        rel = order[pos]
        card = float(rows[graph.relations[rel]])
        build = max(1.0, cur) * INTERMEDIATE_WIDTH
        rec = {"join_type": "Hash Join", "left_card": cur, "right_card": card,
               "equality": 1,
               "left_width": widths[graph.relations[order[pos - 1]]],
               "right_width": widths[graph.relations[rel]]}
        cur = max(1.0, estimator.predict_rows(params, rec))
        last = _join_cost(build, device_probs[rel], factor)
    return last


def plan_cost(graph, sol: Solution, rows, widths, params, relaxed=False,
              pinned_mib=0.0, order_hint=None):
    """离散解按硬设备计价（0/1）；relaxed=True 时按 sigmoid 连续概率计价。"""
    desc = decode(graph, sol, LIMITS, order=order_hint)
    if not desc["legal"]:
        return math.inf, desc
    order = [graph.relations.index(r) for r in desc["order"]]
    if relaxed:
        soft = np.array([_sigmoid(float(x)) for x in sol.device])
    else:
        soft = np.array([1.0 if float(x) > 0 else 0.0 for x in sol.device])
    cache_p = _sigmoid(float(sol.residency[0]))
    workers = WORKER_CHOICES[int(np.argmax(sol.parallel))]
    cost = score_order(graph, order, soft, cache_p, workers, rows, widths, params,
                       relaxed=relaxed, direction=np.asarray(sol.direction),
                       pinned_mib=pinned_mib)
    p_fusion = min(1.0, max(0.0, float(getattr(sol, "fusion", 0.0))))
    if p_fusion > 0:
        component = _last_join_cost(graph, order, soft, cache_p, workers,
                                    rows, widths, params)
        cost -= p_fusion * (1.0 - FUSION_FACTOR) * component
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
    """固定顺序与内侧构建下，对设备 logits 与缓存 logit 求平滑代价及梯度。

    方向变量为离散变量，不进入这里的梯度；连接项按内表构建侧字节计价。
    """
    n = graph.n
    factor = _parallel_factor(workers)
    p = np.array([_sigmoid(float(x)) for x in device_logits])
    pc = _sigmoid(float(cache_logit))
    cache_mult = pc * CACHE_FACTOR + (1.0 - pc)
    cost = 0.0
    grad = np.zeros(n)
    gcache = 0.0

    def scan_terms(i, card):
        nonlocal cost, gcache
        gpu = scan_ms("gpu", card) * cache_mult
        cpu = scan_ms("cpu", card) / factor
        cost += p[i] * gpu + (1.0 - p[i]) * cpu
        grad[i] += (gpu - cpu) * p[i] * (1.0 - p[i])
        gcache += p[i] * scan_ms("gpu", card) * (CACHE_FACTOR - 1.0) * pc * (1.0 - pc)

    cur = float(rows[graph.relations[order[0]]])
    scan_terms(order[0], cur)
    for pos in range(1, len(order)):
        rel = order[pos]
        card = float(rows[graph.relations[rel]])
        scan_terms(rel, card)
        rec = {"join_type": "Hash Join", "left_card": cur,
               "right_card": card, "equality": 1,
               "left_width": widths[graph.relations[order[pos - 1]]],
               "right_width": widths[graph.relations[rel]]}
        gpu = join_ms(max(1.0, cur) * INTERMEDIATE_WIDTH)
        cur = max(1.0, estimator.predict_rows(params, rec))
        cpu = CPU_JOIN_FACTOR * gpu / factor
        cost += p[rel] * gpu + (1.0 - p[rel]) * cpu
        grad[rel] += (gpu - cpu) * p[rel] * (1.0 - p[rel])

    return cost, grad, gcache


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


FUSION_LEVELS = (0.0, 0.5, 1.0)   # 融合边界门控的松弛取值，离散化为开/关阈值 0.5


def _legalize(graph, sol: Solution, rows, widths, params, pinned_mib,
              order_hint=None):
    """解码不合法时退化为全 GPU；仍不合法返回 (None, inf)。"""
    cost, desc = plan_cost(graph, sol, rows, widths, params, pinned_mib=pinned_mib,
                           order_hint=order_hint)
    if math.isfinite(cost):
        return sol, cost, desc
    fallback = Solution(
        adjacency=sol.adjacency,
        device=np.ones(graph.n),
        algo_gpu=np.tile([1.0, 0.0], (graph.n, 1)),
        algo_cpu=np.tile([1.0, 0.0, 0.0], (graph.n, 1)),
        direction=sol.direction,
        residency=np.full(graph.n, 1.0 if float(np.max(sol.residency)) > 0 else -1.0),
        parallel=sol.parallel,
    )
    cost, desc = plan_cost(graph, fallback, rows, widths, params, pinned_mib=pinned_mib,
                           order_hint=order_hint)
    if math.isfinite(cost):
        return fallback, cost, desc
    return None, math.inf, desc


def _optimize_direction(graph, sol: Solution, order, pinned_mib, rows, widths,
                        params, order_hint=None):
    """逐个连接位置尝试交换构建侧，保留模型代价更低的朝向。"""
    cost, desc = plan_cost(graph, sol, rows, widths, params, pinned_mib=pinned_mib,
                           order_hint=order_hint)
    if not math.isfinite(cost):
        return sol, cost, desc
    improved = True
    while improved:
        improved = False
        for pos in range(1, len(order)):
            inner = order[pos]
            direction = np.array(sol.direction, dtype=float, copy=True)
            direction[inner] = 1.0 if direction[inner] <= 0 else -1.0
            trial = Solution(
                adjacency=sol.adjacency,
                device=sol.device,
                algo_gpu=sol.algo_gpu,
                algo_cpu=sol.algo_cpu,
                direction=direction,
                residency=sol.residency,
                parallel=sol.parallel,
            )
            trial_cost, trial_desc = plan_cost(graph, trial, rows, widths, params,
                                               pinned_mib=pinned_mib,
                                               order_hint=order_hint)
            if trial_cost < cost - 1e-9:
                sol, cost, desc, improved = trial, trial_cost, trial_desc, True
    return sol, cost, desc


def joint_search(graph, rows, widths, params, iters=80, grad_steps=200, lr=1.0,
                 temp=1.0, seed=0, workers_choices=WORKER_CHOICES,
                 pinned_choices=(0.0, 2.0), preagg_choices=(True, False),
                 probe=None, structure="sampled"):
    """联合搜索：每轮生成结构，对设备与驻留做梯度下降，再对方向、Pinned、
    融合与并行度做离散坐标下降；预聚合由 probe 实测选择。

    融合按模型定价（FUSION_FACTOR）；预聚合没有可用的代价模型项，按实测选择。
    structure 取 "sampled" 或 "ascending"。
    """
    rng = np.random.default_rng(seed)
    n = graph.n
    adj = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if graph.edge_pred(i, j):
                adj[i, j] = adj[j, i] = 0.5
    device = np.zeros(n)
    cache = 0.0
    best_model = math.inf
    best_model_solution = None
    best_logits = None
    best_cache = 0.0
    best = None
    best_pending = None
    trace = []
    probes = 0

    def solution_with(tree_adj, direction, pinned_mib, workers):
        return Solution(
            adjacency=tree_adj,
            device=np.where(device > 0, 1.0, -1.0),
            algo_gpu=np.tile([1.0, 0.0], (n, 1)),
            algo_cpu=np.tile([1.0, 0.0, 0.0], (n, 1)),
            direction=direction,
            residency=np.full(n, 1.0 if cache > 0 else -1.0),
            parallel=worker_one_hot(workers),
        )

    for t in range(iters):
        if structure == "ascending":
            order = list(range(n))
            tree = [(i, i + 1) for i in range(n - 1)]
            order_hint = order
        else:
            temperature = max(0.1, temp * (1.0 - t / iters))
            tree = sample_tree(graph, adj, temperature, rng)
            order = _dfs_order(graph, tree, np.ones(n))
            order_hint = None
            for i, j in tree:
                adj[i, j] = adj[j, i] = min(3.0, adj[i, j] + 0.02)
        if len(order) != n:
            continue
        smooth = 0.0
        # 并行度在评分中是 CPU 项乘子，梯度在串行口径下求解不改变设备最优方向
        for _ in range(grad_steps):
            smooth, grad, gcache = smooth_cost_grad(graph, order, device, cache, 0,
                                                    rows, widths, params)
            device -= lr * grad
            cache -= lr * gcache
            np.clip(device, -20.0, 20.0, out=device)
            cache = float(np.clip(cache, -20.0, 20.0))
        tree_adj = np.zeros((n, n))
        for i, j in tree:
            tree_adj[i, j] = tree_adj[j, i] = 1.0

        for pinned_mib in pinned_choices:
            base = solution_with(tree_adj, np.zeros(n), pinned_mib, workers_choices[0])
            base, _, _ = _legalize(graph, base, rows, widths, params, pinned_mib,
                                   order_hint)
            if base is None:
                continue
            base, _, _ = _optimize_direction(graph, base, order, pinned_mib,
                                             rows, widths, params, order_hint)
            for workers in workers_choices:
                for fusion_p in FUSION_LEVELS:
                    sol = Solution(
                        adjacency=base.adjacency,
                        device=base.device,
                        algo_gpu=base.algo_gpu,
                        algo_cpu=base.algo_cpu,
                        direction=base.direction,
                        residency=base.residency,
                        parallel=worker_one_hot(workers),
                        fusion=fusion_p,
                    )
                    cost, desc = plan_cost(graph, sol, rows, widths, params,
                                           pinned_mib=pinned_mib, order_hint=order_hint)
                    if not math.isfinite(cost):
                        continue
                    if cost < best_model - 1e-9:
                        best_model = cost
                        best_pending = (sol, desc, cost, workers, pinned_mib)
                        best_model_solution = (sol, desc, cost, workers, pinned_mib)
                        best_logits = np.array(device, copy=True)
                        best_cache = cache
        if best_pending is not None:
            sol, desc, cost, workers, pinned_mib = best_pending
            best_pending = None
            fusion_flag = float(sol.fusion) >= 0.5
            if probe is None:
                best = {"solution": sol, "descriptor": desc, "model_cost": cost,
                        "measured": None, "fusion": fusion_flag, "preagg": None,
                        "workers": workers, "pinned_mib": pinned_mib}
            else:
                measured = []
                for preagg in preagg_choices:
                    out = probe(desc, {"workers": workers, "pinned_mib": pinned_mib,
                                       "fusion": fusion_flag, "preagg": preagg})
                    probes += 1
                    if out and out.get("ms") is not None:
                        measured.append((out["ms"], fusion_flag, preagg, out))
                if measured:
                    ms, fusion_flag, preagg, out = min(measured, key=lambda r: r[0])
                    if best is None or best["measured"] is None or ms < best["measured"]:
                        best = {"solution": sol, "descriptor": desc,
                                "model_cost": cost, "measured": ms,
                                "fusion": fusion_flag, "preagg": preagg,
                                "workers": workers, "pinned_mib": pinned_mib,
                                "probe": out}
        if t % 10 == 0:
            trace.append({"iter": t, "best_model": round(best_model, 2),
                          "best_measured": (round(best["measured"], 1)
                                            if best and best["measured"] else None),
                          "probes": probes})

    if best is None and best_model_solution is not None:
        sol, desc, cost, workers, pinned_mib = best_model_solution
        best = {"solution": sol, "descriptor": desc, "model_cost": cost,
                "measured": None, "fusion": None, "preagg": None,
                "workers": workers, "pinned_mib": pinned_mib}
    if best is None:
        chain = np.zeros((n, n))
        for i in range(n - 1):
            chain[i, i + 1] = chain[i + 1, i] = 1.0
        sol = Solution(
            adjacency=chain,
            device=np.ones(n),
            algo_gpu=np.tile([1.0, 0.0], (n, 1)),
            algo_cpu=np.tile([1.0, 0.0, 0.0], (n, 1)),
            direction=np.zeros(n),
            residency=np.ones(n),
            parallel=worker_one_hot(workers_choices[0]),
        )
        cost, desc = plan_cost(graph, sol, rows, widths, params,
                               pinned_mib=pinned_choices[0],
                               order_hint=(list(range(n)) if structure == "ascending"
                                           else None))
        best = {"solution": sol, "descriptor": desc, "model_cost": cost,
                "measured": None, "fusion": False, "preagg": None,
                "workers": workers_choices[0], "pinned_mib": pinned_choices[0]}
    relaxed = best["model_cost"]
    if best_logits is not None:
        best_order = [graph.relations.index(r) for r in best["descriptor"]["order"]]
        soft_sol = Solution(
            adjacency=best["solution"].adjacency,
            device=best_logits,
            algo_gpu=best["solution"].algo_gpu,
            algo_cpu=best["solution"].algo_cpu,
            direction=best["solution"].direction,
            residency=np.full(n, best_cache),
            parallel=best["solution"].parallel,
            fusion=best["solution"].fusion,
        )
        relaxed_val, _ = plan_cost(graph, soft_sol, rows, widths, params,
                                   relaxed=True, pinned_mib=best["pinned_mib"],
                                   order_hint=best_order)
        if math.isfinite(relaxed_val) and relaxed_val > 0:
            relaxed = relaxed_val
    return {"solution": best["solution"], "descriptor": best["descriptor"],
            "discrete_cost": best["model_cost"],
            "measured_ms": best["measured"],
            "fusion": best["fusion"], "preagg": best["preagg"],
            "workers": best["workers"], "pinned_mib": best["pinned_mib"],
            "relaxed_cost": relaxed,
            "gap": (relaxed / best["model_cost"] - 1.0) if best["model_cost"] else None,
            "iterations": iters, "probes": probes, "trace": trace}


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
