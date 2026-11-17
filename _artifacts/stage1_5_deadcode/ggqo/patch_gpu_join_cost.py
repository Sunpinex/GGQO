#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""修 PG-Strom 的一个代价模型 bug：pinned 内表把内表的 run_cost 整个抹掉。

问题
----
`gpu_join.c` 里给连接算代价时：

    inner_cost += inner_path->total_cost;
    if (pp_inner->inner_pinned_buffer)
        inner_cost -= inner_final_cost;      // ← 又减一遍
    else
        inner_cost += cpu_tuple_cost * inner_nrows;

而 `inner_final_cost` 在同一个文件 264 行被赋成 `pp_temp->final_cost`，
pp_temp 是内表路径的**副本**，所以它就等于内表路径自己的 final_cost。

PostgreSQL 里 total_cost = startup_cost + run_cost，
于是 `total_cost - final_cost ≈ startup_cost` —— **内表的 run_cost 被整条抹掉了**。
后果：拿一张大表当内表的连接方案，在优化器眼里近乎免费，于是它选了一个
运行起来很慢的连接顺序。

实测证据（2026-11-08，TPC-H q03，pg_strom.pinned_inner_buffer_threshold）：

    阈值 0     计划：lineitem 做外表     代价 148442   运行 241 ms
    阈值 64MB  计划：lineitem 做内表     代价 146881   运行 456 ms（1.9 倍）

那 781 的代价差就是被抹掉的一部分 run_cost，刚好够翻转计划选择。

修复
----
pinned 缓冲省掉的是"内表被反复装载"，不是内表自身的扫描与计算。
所以两条分支都只加一次物化成本，不再做任何减法。

用法：
    python src/ggqo/patch_gpu_join_cost.py --src /home/xsy/GGQO/pg-strom-master
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARK = "GGQO_COSTFIX"

OLD = """	inner_cost += inner_path->total_cost;
	if (pp_inner->inner_pinned_buffer)
		inner_cost -= inner_final_cost;
	else
		inner_cost += cpu_tuple_cost * inner_nrows;"""

NEW = """	inner_cost += inner_path->total_cost;
	/*
	 * GGQO_COSTFIX：这里原本是
	 *     if (pp_inner->inner_pinned_buffer)
	 *         inner_cost -= inner_final_cost;
	 * 而 inner_final_cost 就是内表路径的 final_cost，于是
	 *     inner_cost = total_cost - final_cost ≈ startup_cost
	 * —— 内表的 run_cost 被整条抹掉，"拿大表当内表"看起来几乎免费，
	 * 优化器因此会选一个运行时慢得多的连接顺序。
	 *
	 * 实测（2026-11-08，TPC-H q03，threshold=64MB）：
	 *   计划从"lineitem 做外表"翻转成"lineitem 做内表"，
	 *   代价 148442 → 146881，运行 241ms → 456ms（1.9 倍）。
	 *
	 * 修复：pinned 省掉的是"内表反复装载"，不是内表自身的扫描与计算。
	 * 两条分支都只加一次物化成本。
	 */
	if (!pp_inner->inner_pinned_buffer)
		inner_cost += cpu_tuple_cost * inner_nrows;"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/xsy/GGQO/pg-strom-master")
    args = ap.parse_args()
    p = Path(args.src) / "src" / "gpu_join.c"
    t = p.read_text(encoding="utf-8")
    if MARK in t:
        print("  gpu_join.c: 已修过，跳过")
        return 0
    if OLD not in t:
        print("  ! 找不到代价计算的锚点，中止")
        return 1
    p.write_text(t.replace(OLD, NEW, 1), encoding="utf-8")
    print("  gpu_join.c: 已修复 pinned 内表的代价计算")
    print("  下一步 make && make install && restart_db.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
