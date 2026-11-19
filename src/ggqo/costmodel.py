# -*- coding: utf-8 -*-
"""阶段 6：可微异构代价模型（标定参数版）。

所有时间单位为毫秒；输入为行数、字节数与并发度。
参数来源：results/stage6/microbench.json、transfer.json、parallel_fit.json、concurrency_model.json。
"""
from __future__ import annotations

import math

SCAN = {
    "cpu": {"startup": 0.54, "ms_per_mrow": 115.43},
    "gpu": {"a": 6.133, "b": 0.000943, "c": 0.735},
}
JOIN = {"startup": 98.29, "ms_per_mib": 5.09}
PCIE_GB_S = 25.0
JOIN_BUILD_MS_PER_MIB = 5.05
CACHE_FACTOR = 0.298
FUSION_FACTOR = 0.90        # 阶段 9 标定：融合开/关耗时比中位 0.90（七条查询，跨度 0.76–1.05）
PEAK_MEM = {"base_mib": 1596.0, "mib_per_group": 0.00016}
PARALLEL = {"A": 7.9, "b": 0.14}
INTERFERENCE = {"default": 0.12, "tpch_q10": 0.61}
PINNED = {
    "min_threshold_mib": 1,
    "min_partition_mib": 1024,
    "trigger_estimate_mib": 17.0,
}
MS_PER_COST = 0.0037
PARALLEL_RULE = {"min_table_rows": 236145.0, "workers": 2, "gain_threshold": 0.05}
MODEL_VERSION = "stage7-2026-11-17"


def ms_to_pg(ms: float) -> float:
    """毫秒换算为 PostgreSQL 代价单位。"""
    return ms / MS_PER_COST


def pg_to_ms(cost: float) -> float:
    """PostgreSQL 代价单位换算为毫秒。"""
    return cost * MS_PER_COST


def parallel_workers(max_table_rows: float) -> int:
    """并行度规则：最大表行数达到阈值时启用两个 worker。"""
    return PARALLEL_RULE["workers"] if max_table_rows >= PARALLEL_RULE["min_table_rows"] else 0



def scan_ms(device: str, rows: float, workers: int = 0, cache_hit: bool = False) -> float:
    """扫描时间；workers=0 表示串行。GPU 使用幂律，CPU 使用线性。"""
    if device == "gpu":
        base = SCAN["gpu"]
        serial = base["a"] + (base["b"] * rows ** base["c"] if rows > 0 else 0.0)
    else:
        base = SCAN["cpu"]
        serial = base["startup"] + rows / 1e6 * base["ms_per_mrow"]
    if cache_hit:
        serial *= CACHE_FACTOR
    if workers <= 0 or device == "gpu":
        return serial
    speedup = 1.0 + PARALLEL["A"] * (1.0 - math.exp(-PARALLEL["b"] * workers))
    return serial / speedup


def transfer_ms(nbytes: float) -> float:
    """纯 PCIe 传输时间，按 25 GB/s 计。"""
    return nbytes / (PCIE_GB_S * 1e9) * 1000.0


def peak_mib(num_groups: float) -> float:
    """聚合峰值显存估算。"""
    return PEAK_MEM["base_mib"] + num_groups * PEAK_MEM["mib_per_group"]


def pinned_plan(buffer_bytes: float, threshold_mib: float,
                partition_mib: float, n_gpus: int) -> dict:
    """Pinned 内层缓冲的分区与重扫。

    触发条件按规划器的估算大小判断；实测 Q10 的边界在 15 MB 与 20 MB 之间。
    分区数受宿主限制不得超过已校验 GPU 数，超过会报错；
    因此在可执行范围内重扫次数恒为 1。
    """
    mib = buffer_bytes / (1024 * 1024)
    if threshold_mib <= 0 or mib < threshold_mib:
        return {"triggered": False, "partitions": 0, "rescans": 1,
                "supported": True}
    partition_mib = max(partition_mib, PINNED["min_partition_mib"])
    divisor = max(1, math.ceil(mib / partition_mib))
    supported = divisor <= n_gpus
    partitions = min(divisor, n_gpus)
    rescans = math.ceil(partitions / n_gpus) if n_gpus > 0 else 1
    return {"triggered": True, "partitions": partitions, "rescans": rescans,
            "supported": supported}


def join_ms(build_bytes: float, workers: int = 0, device: str = "gpu") -> float:
    """连接时间：启动 + 缓冲区传输项 + 构建与哈希。

    build_bytes 为 GpuJoin 连接缓冲区字节（工作集），不是 DMA 传输量。
    workers 只换算 CPU 连接：GPU 连接的实测耗时与 worker 数无关（阶段 7 复核）。
    """
    mib = build_bytes / (1024 * 1024)
    base = JOIN["startup"] + transfer_ms(build_bytes) + mib * JOIN_BUILD_MS_PER_MIB
    if workers <= 0 or device != "cpu":
        return base
    speedup = 1.0 + PARALLEL["A"] * (1.0 - math.exp(-PARALLEL["b"] * workers))
    return base / speedup


def interference(ms: float, n: int, query: str = "") -> float:
    """并发干扰：n 为同时执行的查询数。"""
    if n <= 1:
        return ms
    c = INTERFERENCE.get(query, INTERFERENCE["default"])
    return ms * (1.0 + c * (n - 1))


def estimate(plan: dict, n_concurrent: int = 1) -> float:
    """按计划特征估算耗时；plan 需含 device/rows/build_bytes/workers/query。"""
    if plan.get("build_bytes"):
        ms = join_ms(plan["build_bytes"], plan.get("workers", 0),
                     plan.get("device", "gpu"))
    else:
        ms = scan_ms(plan["device"], plan["rows"], plan.get("workers", 0))
    return interference(ms, n_concurrent, plan.get("query", ""))
