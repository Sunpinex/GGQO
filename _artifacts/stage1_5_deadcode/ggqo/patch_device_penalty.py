#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A2：把"硬屏蔽 GPU 路径"改成"代价惩罚"（方案 §2.5 模式①）。

方案依据
--------
> ①**通过代价竞争选出 φ\\***——**仅施加代价惩罚**、由优化器按代价自然选出，
> 用于**检验代价模型**；
> ②**直接注入目标计划**——绕过代价竞争直接落地 φ\\*，**不能用于检验代价模型**。

现状（模式②）：三个算子入口都是"目标 CPU 就直接 return"，GPU 路径根本不进规划器。
A2 改成模式①：新增 GUC `pg_strom.device_penalty`（默认 off＝保持原硬屏蔽行为）。
  · on 且目标 CPU → 不 return，给该 GPU 路径 **+disable_cost**（抬价）
  · on 且目标 GPU → 给该 GPU 路径 **−disable_cost**（降价，使其胜出）

落点：main.c（GUC + 计算函数）、gpu_scan.c、gpu_join.c。
preagg 暂不处理（其 add_path 分散在构建器内部）。

用法：
    python src/ggqo/patch_device_penalty.py --src /home/xsy/GGQO/pg-strom-master
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARK = "GGQO_PENALTY"

# ---------- main.c ----------
VAR_ANCHOR = """bool						pgstrom_enable_fusion = true;"""
VAR_NEW = """bool						pgstrom_enable_fusion = true;

/* GGQO_PENALTY: true = 用代价惩罚代替硬屏蔽（§2.5 模式①） */
bool						pgstrom_device_penalty = false;"""

FUNC_ANCHOR = """void
pgstrom_remember_custom_path(PlannerInfo *root,"""
FUNC_NEW = """/*
 * GGQO_PENALTY：按 device_map 给出的目标设备，返回应施加的**代价增量**。
 * 模式①（§2.5）：不屏蔽路径，只调整代价，让优化器按代价自然选出 φ*。
 */
double
pgstrom_device_penalty_cost(int optype, Bitmapset *relids, PlannerInfo *root,
							double rows, int width)
{
	PgStromForceDevice result;

	if (!pgstrom_device_penalty)
		return 0.0;
	result = pgstrom_resolve_device(optype, relids, root, rows, width);
	if (result == PGSTROM_FORCE_CPU)
		return (double)disable_cost;
	if (result == PGSTROM_FORCE_GPU)
		return -(double)disable_cost;
	return 0.0;
}

void
pgstrom_remember_custom_path(PlannerInfo *root,"""

GUC_ANCHOR = """	DefineCustomStringVariable("pg_strom.device_map","""
GUC_NEW = """	DefineCustomBoolVariable("pg_strom.device_penalty",
							 "GGQO_PENALTY: cost penalties instead of hard-blocking"
							 " GPU paths (proposal 2.5 mode-1)",
							 NULL,
							 &pgstrom_device_penalty,
							 false,
							 PGC_USERSET,
							 GUC_NOT_IN_SAMPLE,
							 NULL, NULL, NULL);

	DefineCustomStringVariable("pg_strom.device_map","""

# ---------- pg_strom.h ----------
HDR_ANCHOR = """extern bool pgstrom_enable_fusion;"""
HDR_NEW = """extern bool pgstrom_enable_fusion;

/* GGQO_PENALTY */
extern bool pgstrom_device_penalty;
extern double pgstrom_device_penalty_cost(int optype, Bitmapset *relids,
										  PlannerInfo *root,
										  double rows, int width);"""

# ---------- gpu_scan.c ----------
SCAN_GUARD_OLD = """	if (pgstrom_resolve_device(PGSTROM_OP_SCAN, baserel->relids, root,
						   baserel->rows, baserel->reltarget->width)
		== PGSTROM_FORCE_CPU)
		return;"""
SCAN_GUARD_NEW = """	/* GGQO_PENALTY: 软模式下不 return，改用代价惩罚（§2.5 模式①） */
	if (!pgstrom_device_penalty &&
		pgstrom_resolve_device(PGSTROM_OP_SCAN, baserel->relids, root,
							   baserel->rows, baserel->reltarget->width)
		== PGSTROM_FORCE_CPU)
		return;"""

SCAN_ADD_OLD = """	if (pp_info->scan_quals != NIL)
	{
		if (pgstrom_force_device == PGSTROM_FORCE_GPU)"""
SCAN_ADD_NEW = """	if (pp_info->scan_quals != NIL)
	{
		/* GGQO_PENALTY：按 map 施加软惩罚 */
		if (pgstrom_device_penalty)
			cpath->path.total_cost =
				Max(0.0, cpath->path.total_cost +
					pgstrom_device_penalty_cost(PGSTROM_OP_SCAN, baserel->relids,
												root, baserel->rows,
												baserel->reltarget->width));
		if (pgstrom_force_device == PGSTROM_FORCE_GPU)"""

# ---------- gpu_join.c ----------
JOIN_GUARD_OLD = """	if (pgstrom_resolve_device(PGSTROM_OP_JOIN, join_rel->relids, root,
						   join_rel->rows, join_rel->reltarget->width)
		== PGSTROM_FORCE_CPU)
		return;"""
JOIN_GUARD_NEW = """	/* GGQO_PENALTY: 软模式下不 return，改用代价惩罚（§2.5 模式①） */
	if (!pgstrom_device_penalty &&
		pgstrom_resolve_device(PGSTROM_OP_JOIN, join_rel->relids, root,
							   join_rel->rows, join_rel->reltarget->width)
		== PGSTROM_FORCE_CPU)
		return;"""

JOIN_ADD_OLD = """		if (pgstrom_force_device == PGSTROM_FORCE_GPU)
			cpath->path.total_cost =
				Max(0.0, cpath->path.total_cost - disable_cost);"""
JOIN_ADD_NEW = """		/* GGQO_PENALTY：按 map 施加软惩罚 */
		if (pgstrom_device_penalty)
			cpath->path.total_cost =
				Max(0.0, cpath->path.total_cost +
					pgstrom_device_penalty_cost(PGSTROM_OP_JOIN, join_rel->relids,
												root, join_rel->rows,
												join_rel->reltarget->width));
		if (pgstrom_force_device == PGSTROM_FORCE_GPU)
			cpath->path.total_cost =
				Max(0.0, cpath->path.total_cost - disable_cost);"""


def patch(path: Path, old: str, new: str, tag: str) -> bool:
    t = path.read_text(encoding="utf-8")
    if new in t:
        return False
    if old not in t:
        print(f"  ! {path.name}: 锚点未找到（{tag}）")
        return False
    path.write_text(t.replace(old, new, 1), encoding="utf-8")
    print(f"  {path.name}: {tag}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/xsy/GGQO/pg-strom-master")
    args = ap.parse_args()
    d = Path(args.src) / "src"

    m = d / "main.c"
    if MARK in m.read_text(encoding="utf-8"):
        print("  已打过补丁，跳过")
        return 0
    patch(m, VAR_ANCHOR, VAR_NEW, "GUC 变量定义")
    patch(m, FUNC_ANCHOR, FUNC_NEW, "惩罚计算函数")
    patch(m, GUC_ANCHOR, GUC_NEW, "GUC 注册")
    patch(d / "pg_strom.h", HDR_ANCHOR, HDR_NEW, "头文件声明")
    patch(d / "gpu_scan.c", SCAN_GUARD_OLD, SCAN_GUARD_NEW, "扫描守卫改软模式")
    patch(d / "gpu_scan.c", SCAN_ADD_OLD, SCAN_ADD_NEW, "扫描施加惩罚")
    patch(d / "gpu_join.c", JOIN_GUARD_OLD, JOIN_GUARD_NEW, "连接守卫改软模式")
    patch(d / "gpu_join.c", JOIN_ADD_OLD, JOIN_ADD_NEW, "连接施加惩罚")
    print("  下一步 make && make install && restart_db.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
