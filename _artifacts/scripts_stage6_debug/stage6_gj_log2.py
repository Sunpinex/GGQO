#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：补充 GpuJoin 构建结果日志。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
J = SRC / "src/gpu_join.c"
text = J.read_text(encoding="utf-8")


def patch(old: str, new: str):
    global text
    if text.count(old) != 1:
        raise SystemExit(f"anchor count={text.count(old)}: {old[:60]!r}")
    text = text.replace(old, new, 1)


patch(
    "\trequired_outer = calc_non_nestloop_required_outer(&outer_path->path,\n"
    "\t\t\t\t\t\t\t\t\t\t\t\t\t  inner_path);\n"
    "\tif (required_outer &&\n"
    "\t\t!bms_overlap(required_outer, extra->param_source_rels))\n"
    "\t\treturn;",
    "\trequired_outer = calc_non_nestloop_required_outer(&outer_path->path,\n"
    "\t\t\t\t\t\t\t\t\t\t\t\t\t  inner_path);\n"
    "\tif (required_outer &&\n"
    "\t\t!bms_overlap(required_outer, extra->param_source_rels))\n"
    "\t{\n"
    "\t\telog(LOG, \"GGQO_GJ code=required_outer relids=%s\",\n"
    "\t\t\t bmsToString(join_rel->relids));\n"
    "\t\treturn;\n"
    "\t}",
)

patch(
    "\tpp_info = __buildGpuJoinPlanInfo(root,\n"
    "\t\t\t\t\t\t\t\t\t join_rel,\n"
    "\t\t\t\t\t\t\t\t\t join_type,\n"
    "\t\t\t\t\t\t\t\t\t restrict_clauses,\n"
    "\t\t\t\t\t\t\t\t\t outer_path,\n"
    "\t\t\t\t\t\t\t\t\t inner_paths_list);",
    "\tpp_info = __buildGpuJoinPlanInfo(root,\n"
    "\t\t\t\t\t\t\t\t\t join_rel,\n"
    "\t\t\t\t\t\t\t\t\t join_type,\n"
    "\t\t\t\t\t\t\t\t\t restrict_clauses,\n"
    "\t\t\t\t\t\t\t\t\t outer_path,\n"
    "\t\t\t\t\t\t\t\t\t inner_paths_list);\n"
    "\tif (pp_info)\n"
    "\t\telog(LOG, \"GGQO_GJ build_ok relids=%s rows=%.0f\",\n"
    "\t\t\t bmsToString(join_rel->relids), join_rel->rows);\n"
    "\telse\n"
    "\t\telog(LOG, \"GGQO_GJ code=build_null relids=%s\",\n"
    "\t\t\t bmsToString(join_rel->relids));",
)

J.write_text(text, encoding="utf-8")
print("patched gj build logs")
