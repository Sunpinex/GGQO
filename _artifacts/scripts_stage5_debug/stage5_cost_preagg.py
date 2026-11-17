#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：代价写入适配层扩展到预聚合路径。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
PRE = SRC / "src/gpu_preagg.c"

text = PRE.read_text(encoding="utf-8")
anchor = (
    "\tcpath->path.startup_cost     = pp_info->startup_cost;\n"
    "\tcpath->path.total_cost       = (pp_info->startup_cost +\n"
    "\t\t\t\t\t\t\t\t\tpp_info->run_cost +\n"
    "\t\t\t\t\t\t\t\t\tpp_info->final_cost);\n"
)
insert = anchor + (
    "\t{\n"
    "\t\tdouble\t\t__s, __t;\n\n"
    "\t\tif (pgstrom_cost_override_lookup(PGSTROM_OP_PREAGG, con->input_rel->relids,\n"
    "\t\t\t\t\t\t\t\t\t\t &__s, &__t))\n"
    "\t\t{\n"
    "\t\t\tdouble\t\t__sum = (pp_info->startup_cost + pp_info->run_cost +\n"
    "\t\t\t\t\t\t\t pp_info->final_cost);\n"
    "\t\t\tdouble\t\t__scale = (__sum > 0.0) ? (__t - __s) / __sum : 1.0;\n\n"
    "\t\t\tpp_info->startup_cost = __s;\n"
    "\t\t\tpp_info->run_cost *= __scale;\n"
    "\t\t\tpp_info->final_cost *= __scale;\n"
    "\t\t\tcpath->path.startup_cost = __s;\n"
    "\t\t\tcpath->path.total_cost = __t;\n"
    "\t\t\telog(LOG, \"GGQO_COSTWRITE preagg relids=%s startup=%.3f total=%.3f\",\n"
    "\t\t\t\t bmsToString(con->input_rel->relids), __s, __t);\n"
    "\t\t}\n"
    "\t}\n"
)
if text.count(anchor) != 1:
    raise SystemExit(f"anchor count={text.count(anchor)}")
PRE.write_text(text.replace(anchor, insert), encoding="utf-8")
print("patched preagg cost adapter")
