#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""允许 Pinned 内层为普通扫描：按需补建 GpuScan 路径。"""
from __future__ import annotations

from pathlib import Path

SRC = Path("/home/xsy/GGQO/pg-strom-master/src")
scan = (SRC / "gpu_scan.c").read_text(encoding="utf-8")
join = (SRC / "gpu_join.c").read_text(encoding="utf-8")
hdr = (SRC / "pg_strom.h").read_text(encoding="utf-8")

wrapper = """
/*
 * pgstrom_add_gpuscan_path
 *
 * 供连接规划在需要时补建一条 GpuScan 路径。
 */
void
pgstrom_add_gpuscan_path(PlannerInfo *root, RelOptInfo *baserel)
{
\tIndex\t\t\trtindex = baserel->relid;
\tRangeTblEntry *rte = root->simple_rte_array[rtindex];

\tif (rte->rtekind != RTE_RELATION ||
\t\trte->relkind != RELKIND_RELATION)
\t\treturn;
\tif (pgstrom_find_custom_path(root, baserel, false) != NULL)
\t\treturn;
\t__gpuScanAddCustomPath(root, baserel, rtindex, rte, list_make1(baserel));
\tif (pgstrom_resolve_device(PGSTROM_OP_SCAN, baserel->relids, root,
\t\t\t\t\t\t\t   baserel->rows, baserel->reltarget->width)
\t\t== PGSTROM_FORCE_GPU)
\t\tpgstrom_penalize_cpu_paths(baserel);
}
"""
anchor_scan = "/*\n * try_fetch_xpuscan_planinfo\n */"
if "pgstrom_add_gpuscan_path" not in scan:
    idx = scan.index(anchor_scan)
    scan = scan[:idx] + wrapper + "\n" + scan[idx:]

anchor_hdr = "extern pgstromPlanInfo *try_fetch_xpuscan_planinfo"
if "pgstrom_add_gpuscan_path" not in hdr:
    idx = hdr.index(anchor_hdr)
    hdr = (hdr[:idx] +
           "extern void pgstrom_add_gpuscan_path(PlannerInfo *root,\n"
           "\t\t\t\t\t\t\t\t\t RelOptInfo *baserel);\n" + hdr[idx:])

old_sig = """tryPinnedInnerJoinBufferPath(pgstromPlanInfo *pp_info,"""
new_sig = """tryPinnedInnerJoinBufferPath(PlannerInfo *root,
\t\t\t\t\t\t\t pgstromPlanInfo *pp_info,"""
if old_sig in join and "PlannerInfo *root,\n\t\t\t\t\t\t\t pgstromPlanInfo" not in join:
    join = join.replace(old_sig, new_sig, 1)

old_call = """\ttemp_path = tryPinnedInnerJoinBufferPath(pp_info,"""
new_call = """\ttemp_path = tryPinnedInnerJoinBufferPath(root,
\t\t\t\t\t\t\t\t\t\t pp_info,"""
if old_call in join and "tryPinnedInnerJoinBufferPath(root," not in join:
    join = join.replace(old_call, new_call, 1)
if "tryPinnedInnerJoinBufferPath(root," not in join:
    # 调用已带 root 时保持原样
    pass

fallback = """\t/* 普通扫描内层：补建一条 GPU 扫描路径 */
\tif (!pgstrom_is_gpuscan_path(inner_path) &&
\t\t!pgstrom_is_gpujoin_path(inner_path) &&
\t\tinner_path->parent &&
\t\tinner_path->parent->reloptkind == RELOPT_BASEREL)
\t{
\t\tPath   *__gpu_path;

\t\tpgstrom_add_gpuscan_path(root, inner_path->parent);
\t\t__gpu_path = pgstrom_find_custom_path(root, inner_path->parent, false);
\t\tif (__gpu_path)
\t\t\tinner_path = __gpu_path;
\t}
\t/* Ok, this inner path can use pinned-buffer */
"""
anchor_ok = "\t/* Ok, this inner path can use pinned-buffer */\n"
if "普通扫描内层：补建" not in join:
    join = join.replace(anchor_ok, fallback, 1)

(SRC / "gpu_scan.c").write_text(scan, encoding="utf-8")
(SRC / "gpu_join.c").write_text(join, encoding="utf-8")
(SRC / "pg_strom.h").write_text(hdr, encoding="utf-8")
print("patched scan fallback for pinned")
