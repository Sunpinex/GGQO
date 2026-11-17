#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""为 PG-Strom 打注入层补丁：新增 GUC `pg_strom.force_device`。

为什么需要这个补丁
------------------
PG-Strom 决定"要不要用 GPU"的唯一依据是代价估算。我们算出一个更优的计划后，
没有任何手段让 PostgreSQL 按它执行——估算说 CPU 便宜，它就不注入 GPU 路径。

本补丁提供一个强制开关，使"指定的算子走指定设备"成为可能：

  auto : 保持原生行为（默认，不改变任何现有测试结果）
  cpu  : 不注入 GPU 路径，且**不登记到侧表**
  gpu  : 注入 GPU 路径，并减价使其必然最优（减 disable_cost，夹到 0）

为什么"绑 CPU"必须同时跳过侧表
------------------------------
PG-Strom 在 main.c 里维护一张自定义路径的侧表，后续钩子会把表里的路径重新
加入 pathlist。只跳过 add_path() 而不跳过侧表登记，被删掉的路径会被拉回来——
这正是方案 §2.5 特别标注的陷阱。

改动范围（最小侵入）
--------------------
只改三个文件里的注入点：gpu_scan.c、gpu_join.c、gpu_preagg.c。
每个文件都是同一套三处改动：
  1. 文件顶部声明 GUC 变量
  2. 初始化函数里注册 GUC
  3. 注入点加一个判断分支
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

SRC = Path(os.environ.get("GGQO_PGSTROM_SRC", "/opt/pg-strom-master/src"))

# --------------------------------------------------------------------------- #
# 共享头：把开关和辅助函数放在 pg_strom.h 里，三个 .c 都能用
# --------------------------------------------------------------------------- #
HEADER_DECL = """
/* ---- 注入层：强制设备选择（本项目新增） ---- */
typedef enum
{
    PGSTROM_FORCE_AUTO = 0,     /* 原生行为 */
    PGSTROM_FORCE_CPU,          /* 不注入 GPU 路径，也不登记侧表 */
    PGSTROM_FORCE_GPU           /* 注入 GPU 路径，并抬价到必然最优 */
} PgStromForceDevice;

extern PgStromForceDevice	pgstrom_force_device;
extern void pgstrom_init_force_device_guc(void);
"""

HEADER_IMPL = """
/* ---- 注入层：强制设备选择（本项目新增） ---- */

/*
 * 为什么用 enum 而不是直接用字符串比较：
 *   注入点在规划器里会被调用成百上千次，每次做字符串比较是浪费。
 *   GUC 变更频率极低，在 assign_hook 里转成 enum 一次即可。
 */
PgStromForceDevice	pgstrom_force_device = PGSTROM_FORCE_AUTO;

static const struct config_enum_entry force_device_options[] = {
    {"auto", PGSTROM_FORCE_AUTO, false},
    {"cpu",  PGSTROM_FORCE_CPU,  false},
    {"gpu",  PGSTROM_FORCE_GPU,  false},
    {NULL, 0, false}
};

void
pgstrom_init_force_device_guc(void)
{
    DefineCustomEnumVariable("pg_strom.force_device",
                             "Force device selection for injected GPU paths",
                             "auto = native behavior; cpu = do not inject GPU paths; "
                             "gpu = inject and make them always cheapest",
                             (int *)&pgstrom_force_device,
                             PGSTROM_FORCE_AUTO,
                             force_device_options,
                             PGC_USERSET,
                             GUC_NOT_IN_SAMPLE,
                             NULL, NULL, NULL);
}
"""


def patch_header() -> None:
    p = SRC / "pg_strom.h"
    text = p.read_text(encoding="utf-8", errors="surrogateescape")
    if "pgstrom_force_device" in text:
        print("  pg_strom.h 已打过补丁，跳过")
        return
    anchor = "extern void		pgstrom_remember_custom_path(PlannerInfo *root,"
    if anchor not in text:
        print("  ! pg_strom.h 找不到锚点")
        return
    text = text.replace(anchor, HEADER_DECL + "\n" + anchor, 1)
    p.write_text(text, encoding="utf-8", errors="surrogateescape")
    print("  pg_strom.h 已加入声明")


def patch_init() -> None:
    """在 main.c 的初始化里注册 GUC。"""
    p = SRC / "main.c"
    text = p.read_text(encoding="utf-8", errors="surrogateescape")
    if "pgstrom_init_force_device_guc()" in text and "GUC 注册" not in text:
        print("  main.c 已打过补丁，跳过")
        return
    # 实现体插在 remember_custom_path 之前
    anchor = "pgstrom_remember_custom_path(PlannerInfo *root,"
    if anchor in text and "PgStromForceDevice" not in text:
        idx = text.index(anchor)
        # 回退到该函数定义前面的注释块起点
        start = text.rfind("\n/*", 0, idx)
        start = start + 1 if start != -1 else idx
        text = text[:start] + HEADER_IMPL + "\n" + text[start:]
    # 注册调用：放进 pgstrom_init 之类的函数里
    reg_anchor = "pgstrom_init_gpu_scan();"
    if reg_anchor in text:
        text = text.replace(reg_anchor,
                            "/* GUC 注册 */\n\tpgstrom_init_force_device_guc();\n\t"
                            + reg_anchor, 1)
        print("  main.c 已注册 GUC")
    else:
        print("  ! main.c 找不到初始化锚点，需手工注册")
    p.write_text(text, encoding="utf-8", errors="surrogateescape")


def patch_injection(fname: str, kind: str) -> None:
    """在三个注入点加判断。"""
    p = SRC / fname
    text = p.read_text(encoding="utf-8", errors="surrogateescape")
    if "pgstrom_force_device" in text:
        print(f"  {fname} 已打过补丁，跳过")
        return

    if kind == "scan":
        old = """	if (pp_info->host_quals == NIL)
		pgstrom_remember_custom_path(root, baserel, cpath, parallel_nworkers > 0);
	if (pp_info->scan_quals != NIL)
	{
		if (parallel_nworkers == 0)
			add_path(baserel, &cpath->path);
		else
			add_partial_path(baserel, &cpath->path);
	}"""
        new = """	/*
	 * 注入层：强制设备选择。
	 *
	 * PGSTROM_FORCE_CPU 时直接返回，既不登记侧表也不注入路径。
	 * 两者必须同时跳过——只跳过 add_path 的话，侧表里的条目会在后续钩子
	 * 里被重新拉回来，强制就失效了。
	 */
	if (pgstrom_force_device == PGSTROM_FORCE_CPU)
		return;
	if (pp_info->host_quals == NIL)
		pgstrom_remember_custom_path(root, baserel, cpath, parallel_nworkers > 0);
	if (pp_info->scan_quals != NIL)
	{
		if (pgstrom_force_device == PGSTROM_FORCE_GPU)
			/* 强制 GPU 应减价而非加价：disable_cost 的语义是让路径被放弃 */
			cpath->path.total_cost =
				Max(0.0, cpath->path.total_cost - disable_cost);	/* 抬价到必然最优 */
		if (parallel_nworkers == 0)
			add_path(baserel, &cpath->path);
		else
			add_partial_path(baserel, &cpath->path);
	}"""
        if old in text:
            text = text.replace(old, new, 1)
            print(f"  {fname} 注入点已改")
        else:
            print(f"  ! {fname} 注入点锚点不匹配")
            return

    p.write_text(text, encoding="utf-8", errors="surrogateescape")




def patch_guarded_function(fname: str, func: str) -> None:
    """在某个函数的入口插入 CPU 强制返回。

    为什么按函数入口拦，而不是逐个 add_path 拦：
    一个函数里可能有 3-4 处 add_path（普通/并行/排序版），逐处改既啰嗦又容易漏。
    在入口处 return，函数内所有分支一起失效，语义也更清楚。
    """
    p = SRC / fname
    text = p.read_text(encoding="utf-8", errors="surrogateescape")
    if f"/* force-cpu guard: {func} */" in text:
        print(f"  {fname}:{func} 已有守卫，跳过")
        return

    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if ln.startswith(func + "("):
            start = i
            break
    if start is None:
        print(f"  ! {fname} 找不到 {func}")
        return

    # 从函数名往下找第一个以 '{' 结尾的行（函数体开始）
    brace = None
    for j in range(start, min(start + 20, len(lines))):
        if lines[j].rstrip().endswith("{"):
            brace = j
            break
    if brace is None:
        print(f"  ! {fname}:{func} 找不到函数体起始")
        return

    guard = [
        f"	/* force-cpu guard: {func} */",
        "	if (pgstrom_force_device == PGSTROM_FORCE_CPU)",
        "		return;",
    ]
    lines[brace + 1:brace + 1] = guard
    p.write_text("\n".join(lines) + "\n", encoding="utf-8", errors="surrogateescape")
    print(f"  {fname}:{func} 已加 CPU 守卫")


def patch_disable_cost_for_gpu(fname: str, func: str, marker: str) -> None:
    """在指定函数的 add_path 前减价，实现 force=gpu。

    为什么是减价：disable_cost 在 PostgreSQL 里的语义是「让路径被放弃」。
    加在目标路径上会把强制 GPU 推得更远 —— 实测会让 force_device=gpu
    反而退化成 CPU 计划。减价并夹到 0 才能保证它必然最优。
    """
    p = SRC / fname
    text = p.read_text(encoding="utf-8", errors="surrogateescape")
    if f"/* force-gpu boost: {func} */" in text:
        print(f"  {fname}:{func} 已有 gpu 加价，跳过")
        return
    if marker not in text:
        print(f"  ! {fname} 找不到 marker: {marker[:40]}")
        return
    insert = ("\t\t/* force-gpu boost: " + func + " */\n"
              "\t\t/* 强制 GPU 应减价而非加价（disable_cost 是禁用语义） */\n"
              "\t\tif (pgstrom_force_device == PGSTROM_FORCE_GPU)\n"
              "\t\t\tcpath->path.total_cost =\n"
              "\t\t\t\tMax(0.0, cpath->path.total_cost - disable_cost);\n")
    text = text.replace(marker, insert + marker, 1)
    p.write_text(text, encoding="utf-8", errors="surrogateescape")
    print(f"  {fname}:{func} 已加 gpu 加价")


def main() -> int:
    print("=" * 60)
    print("给 PG-Strom 打注入层补丁")
    print("=" * 60)
    patch_header()
    patch_init()
    patch_injection("gpu_scan.c", "scan")
    # 扩展到 GpuJoin / GpuPreAgg —— 只做 GpuScan 时，多表连接查询绕过了限制
    patch_guarded_function("gpu_join.c", "tryAddSimpleGpuJoinPath")
    patch_guarded_function("gpu_preagg.c", "tryGpuPreAggAddCustomPath")
    patch_disable_cost_for_gpu("gpu_join.c", "tryAddSimpleGpuJoinPath",
                               "\t\tif (!be_parallel)\n\t\t\tadd_path(join_rel, &cpath->path);")
    return 0


if __name__ == "__main__":
    sys.exit(main())
