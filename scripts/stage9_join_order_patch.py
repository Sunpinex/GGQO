#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：为 join_order 增加路径惩罚，强制规划器按指定顺序连接。"""
from __future__ import annotations

from pathlib import Path

SRC = Path("/home/xsy/GGQO/pg-strom-master/src")
join_c = (SRC / "gpu_join.c").read_text(encoding="utf-8")

if "GGQO_JOIN_ORDER_PENALTY" not in join_c:
    anchor = "/*\n * GpuJoinAddCustomPath\n */"
    idx = join_c.index(anchor)
    func = '''/*
 * GGQO_JOIN_ORDER_PENALTY：不在指定前缀内的连接路径乘大系数，
 * 让规划器优先按 join_order 指定的顺序构造连接。
 */
static bool pgstrom_join_order_allows(RelOptInfo *joinrel);

static void
pgstrom_join_order_penalize(RelOptInfo *joinrel)
{
\tListCell   *lc;

\tif (pgstrom_join_order == NULL || pgstrom_join_order[0] == '\\0')
\t\treturn;
\tif (pgstrom_join_order_allows(joinrel))
\t\treturn;
\tforeach(lc, joinrel->pathlist)
\t{
\t\tPath\t   *path = (Path *) lfirst(lc);

\t\tpath->startup_cost *= 1.0e6;
\t\tpath->total_cost *= 1.0e6;
\t}
\tforeach(lc, joinrel->partial_pathlist)
\t{
\t\tPath\t   *path = (Path *) lfirst(lc);

\t\tpath->startup_cost *= 1.0e6;
\t\tpath->total_cost *= 1.0e6;
\t}
}

'''
    join_c = join_c[:idx] + func + join_c[idx:]

if "GGQO_JOIN_ORDER_PENALTY_CALL" not in join_c:
    anchor = "\telog(LOG, \"GGQO_GJ enter relids=%s outer=%s inner=%s type=%d\","
    idx = join_c.index(anchor)
    join_c = (join_c[:idx] + "\t/* GGQO_JOIN_ORDER_PENALTY_CALL */\n"
              "\tpgstrom_join_order_penalize(joinrel);\n\n" + join_c[idx:])

if "static bool pgstrom_join_order_allows(RelOptInfo *joinrel);" not in join_c:
    anchor = "static void\npgstrom_join_order_penalize(RelOptInfo *joinrel)"
    join_c = join_c.replace(
        anchor, "static bool pgstrom_join_order_allows(RelOptInfo *joinrel);\n\n" + anchor)

(SRC / "gpu_join.c").write_text(join_c, encoding="utf-8")
print("patched join_order penalty")
