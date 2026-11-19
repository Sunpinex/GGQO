#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 4 复现补丁：为 join_order 前缀惩罚加会话开关。

`pg_strom.join_order_penalty` 默认 on，保持阶段 9 之后的现行行为；
设为 off 时跳过 1e6 路径惩罚，恢复阶段 4 的硬前缀约束语义。
"""
from __future__ import annotations

from pathlib import Path

SRC = Path("/home/xsy/GGQO/pg-strom-master/src")
main_c = (SRC / "main.c").read_text(encoding="utf-8")
hdr = (SRC / "pg_strom.h").read_text(encoding="utf-8")
join_c = (SRC / "gpu_join.c").read_text(encoding="utf-8")

if "pgstrom_join_order_penalty" not in main_c:
    anchor = "char\t\t\t\t   *pgstrom_fusion_map = NULL;"
    idx = main_c.index(anchor) + len(anchor)
    main_c = main_c[:idx] + "\nbool\t\t\t\t   pgstrom_join_order_penalty = true;" + main_c[idx:]

    anchor = 'DefineCustomStringVariable("pg_strom.fusion_map"'
    start = main_c.index(anchor)
    end = main_c.index(");", start) + 2
    guc = ('\n\n\tDefineCustomBoolVariable("pg_strom.join_order_penalty",\n'
           '\t\t\t\t\t\t\t "GGQO: penalize paths outside the join_order prefixes",\n'
           '\t\t\t\t\t\t\t NULL,\n'
           '\t\t\t\t\t\t\t &pgstrom_join_order_penalty,\n'
           '\t\t\t\t\t\t\t true,\n'
           '\t\t\t\t\t\t\t PGC_USERSET,\n'
           '\t\t\t\t\t\t\t GUC_NOT_IN_SAMPLE,\n'
           '\t\t\t\t\t\t\t NULL, NULL, NULL);')
    main_c = main_c[:end] + guc + main_c[end:]

if "pgstrom_join_order_penalty" not in hdr:
    anchor = "extern bool pgstrom_fusion_map_enabled(Bitmapset *relids);"
    idx = hdr.index(anchor) + len(anchor)
    hdr = (hdr[:idx] +
           "\nextern bool\t\t\t\t   pgstrom_join_order_penalty;" + hdr[idx:])

if "GGQO_PENALTY_GUC" not in join_c:
    anchor = ("static void\n"
              "pgstrom_join_order_penalize(RelOptInfo *joinrel)\n"
              "{\n"
              "\tListCell   *lc;")
    guard = (anchor + "\n\n"
             "\t/* GGQO_PENALTY_GUC：关闭时恢复纯硬前缀约束。 */\n"
             "\tif (!pgstrom_join_order_penalty)\n"
             "\t\treturn;")
    join_c = join_c.replace(anchor, guard, 1)

if "GGQO_PATH_TYPE_FIX" not in join_c:
    # gpu_join.c: pgstrom_find_custom_path 返回 CustomPath*，原声明为 Path*
    join_c = join_c.replace("\t\tPath   *__gpu_path;",
                            "\t\t/* GGQO_PATH_TYPE_FIX */\n"
                            "\t\tCustomPath *__gpu_path;", 1)
    join_c = join_c.replace("\t\t\tinner_path = __gpu_path;",
                            "\t\t\tinner_path = (Path *)__gpu_path;", 1)

(SRC / "main.c").write_text(main_c, encoding="utf-8")
(SRC / "pg_strom.h").write_text(hdr, encoding="utf-8")
(SRC / "gpu_join.c").write_text(join_c, encoding="utf-8")
print("patched join_order_penalty")
