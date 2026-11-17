#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实现 §2.7 要求的调试 GUC `pg_strom.enable_fusion`（关闭融合）。

方案依据
--------
> §2.7 融合内核的计时粒度处理：
> 1. **训练标签期关闭融合（首选）**：新增调试 GUC `pg_strom.enable_fusion`，
>    落点在**路径构造 + 计划重写**两处加条件分支，需验证不破坏计划合法性与正确性。

为什么需要它
------------
PG-Strom 把 Scan / Join / PreAgg 合成一个 Custom Scan 节点（融合），导致：
  · 计划里 Gpu* 节点数远少于决策点数 → §2.5 的逐算子 φ* 校验无法进行；
  · 逐算子计时不可得 → 标签粒度退化。

实测（q09）：模型给了 3 个决策点，实际计划里有 15 个 GpuPreAgg 节点（分区 × 融合）。

实现
----
融合点在 `gpu_preagg.c: tryAddSimpleGpuPreAggPath()`——它把输入路径的
`custom_paths`（GPU 子计划）整体并入 GpuPreAgg。关掉它，scan/join 就以独立节点出现。

注意：这个模式改变了执行形态（少一个融合内核），
**只能用于采集标签与做逐算子校验，不能用于端到端性能结论**。

用法：
    python src/ggqo/patch_enable_fusion.py --src /home/xsy/GGQO/pg-strom-master
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARK = "GGQO_FUSION"

GUARD_OLD = """{
	xpugroupby_build_path_context con;
	pgstromPlanInfo *pp_input = linitial(input_path->custom_private);
	Query	   *parse = root->parse;"""

GUARD_NEW = """{
	/*
	 * GGQO_FUSION：关闭融合（§2.7）。
	 *
	 * 这个函数把输入路径的 custom_paths（GPU 子计划）整体并入 GpuPreAgg，
	 * 于是 Scan/Join/PreAgg 塌缩成一个节点，逐算子设备与计时都不可观测。
	 * enable_fusion=off 时直接返回，使 scan/join 以独立节点出现。
	 */
	if (!pgstrom_enable_fusion)
		return;

	xpugroupby_build_path_context con;
	pgstromPlanInfo *pp_input = linitial(input_path->custom_private);
	Query	   *parse = root->parse;"""

DECL_OLD = """#define PGSTROM_OP_JOIN     1"""

DECL_NEW = """/* GGQO_FUSION: 关闭融合的调试开关（§2.7） */
extern bool pgstrom_enable_fusion;

#define PGSTROM_OP_JOIN     1"""

GUC_ANCHOR = """	DefineCustomBoolVariable("pg_strom.enable_gpupreagg","""

GUC_NEW = """	DefineCustomBoolVariable("pg_strom.enable_fusion",
							 "Enables fusion of Scan/Join/PreAgg into one kernel"
							 " (debug: turn off to make per-operator devices observable)",
							 NULL,
							 &pgstrom_enable_fusion,
							 true,
							 PGC_USERSET,
							 GUC_NOT_IN_SAMPLE,
							 NULL, NULL, NULL);

	DefineCustomBoolVariable("pg_strom.enable_gpupreagg","""

VAR_NEW = """/* GGQO_FUSION: 默认开启；关闭后 scan/join 不再被并入 preagg（§2.7） */
bool						pgstrom_enable_fusion = true;"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/xsy/GGQO/pg-strom-master")
    args = ap.parse_args()
    d = Path(args.src) / "src"

    pre = d / "gpu_preagg.c"
    t = pre.read_text(encoding="utf-8")
    if MARK in t:
        print("  已打过补丁，跳过")
        return 0

    assert GUARD_OLD in t, "gpu_preagg.c: 融合守卫锚点未找到"
    t = t.replace(GUARD_OLD, GUARD_NEW, 1)
    assert GUC_ANCHOR in t, "gpu_preagg.c: GUC 注册锚点未找到"
    t = t.replace(GUC_ANCHOR, GUC_NEW, 1)
    pre.write_text(t, encoding="utf-8")
    print("  gpu_preagg.c: 融合守卫 + GUC 注册已加")

    hdr = d / "pg_strom.h"
    h = hdr.read_text(encoding="utf-8")
    if MARK not in h:
        assert DECL_OLD in h, "pg_strom.h: 声明锚点未找到"
        hdr.write_text(h.replace(DECL_OLD, DECL_NEW, 1), encoding="utf-8")
        print("  pg_strom.h: 变量声明已加")

    main_c = d / "main.c"
    m = main_c.read_text(encoding="utf-8")
    if "pgstrom_enable_fusion = true;" not in m:
        anchor = "static bool device_log_enabled = false;"
        assert anchor in m, "main.c: 变量定义锚点未找到"
        m = m.replace(anchor, VAR_NEW + "\n\n" + anchor, 1)
        main_c.write_text(m, encoding="utf-8")
        print("  main.c: 变量定义已加")
    print("  下一步 make && make install && restart_db.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
