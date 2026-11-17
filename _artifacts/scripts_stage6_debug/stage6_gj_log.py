#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：GpuJoin 路径生成拒绝原因日志。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
J = SRC / "src/gpu_join.c"
text = J.read_text(encoding="utf-8")


def patch(old: str, new: str, count: int = 1):
    global text
    if text.count(old) != count:
        raise SystemExit(f"anchor count={text.count(old)}: {old[:50]!r}")
    text = text.replace(old, new, count)


patch(
    "\t/* calls secondary module if exists */\n\tif (set_join_pathlist_next)",
    "\telog(LOG, \"GGQO_GJ enter relids=%s outer=%s inner=%s type=%d\",\n"
    "\t\t bmsToString(joinrel->relids), bmsToString(outerrel->relids),\n"
    "\t\t bmsToString(innerrel->relids), (int)join_type);\n"
    "\t/* calls secondary module if exists */\n\tif (set_join_pathlist_next)",
)

patch(
    "\t\t== PGSTROM_FORCE_CPU)\n\t\treturn;",
    "\t\t== PGSTROM_FORCE_CPU)\n\t{\n"
    "\t\telog(LOG, \"GGQO_GJ code=force_cpu relids=%s\", bmsToString(join_rel->relids));\n"
    "\t\treturn;\n\t}",
)

patch(
    "\touter_path = pgstrom_find_custom_path(root, outer_rel, be_parallel);\n\tif (!outer_path)\n\t\treturn;",
    "\touter_path = pgstrom_find_custom_path(root, outer_rel, be_parallel);\n\tif (!outer_path)\n\t{\n"
    "\t\telog(LOG, \"GGQO_GJ code=no_outer relids=%s outer=%s\",\n"
    "\t\t\t bmsToString(join_rel->relids), bmsToString(outer_rel->relids));\n"
    "\t\treturn;\n\t}",
)

patch(
    "\t\t\treturn;\n\t}\n\trequired_outer = calc_non_nestloop_required_outer",
    "\t\t{\n"
    "\t\t\telog(LOG, \"GGQO_GJ code=partition_outer relids=%s\",\n"
    "\t\t\t\t bmsToString(join_rel->relids));\n"
    "\t\t\treturn;\n"
    "\t\t}\n\t}\n\trequired_outer = calc_non_nestloop_required_outer",
)

patch(
    "\tif (restrict_clauses == NIL)\n\t\treturn;",
    "\tif (restrict_clauses == NIL)\n\t{\n"
    "\t\telog(LOG, \"GGQO_GJ code=no_quals relids=%s\", bmsToString(join_rel->relids));\n"
    "\t\treturn;\n\t}",
)

J.write_text(text, encoding="utf-8")
print("patched gpu join rejection logs")
