#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：修正代价适配层的段分配，使段和恒等于总代价。"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")


def fix(path: Path, pattern: str, repl: str, expect: int):
    text = path.read_text(encoding="utf-8")
    new, count = re.subn(pattern, repl, text, flags=re.S)
    if count != expect:
        raise SystemExit(f"{path}: replaced {count}, expected {expect}")
    path.write_text(new, encoding="utf-8")


JOIN_OLD = (
    r"double\s+__sum = \(pp_info->startup_cost \+ pp_info->inner_cost \+\s*"
    r"pp_info->run_cost \+\s*pp_info->final_cost\);\s*"
    r"double\s+__scale = [^;]+;\s*"
    r"pp_info->startup_cost = __s;\s*"
    r"pp_info->inner_cost \*= __scale;\s*"
    r"pp_info->run_cost \*= __scale;\s*"
    r"pp_info->final_cost \*= __scale;"
)
JOIN_NEW = (
    "double\t\t__rem = __t - __s;\n"
    "\t\t\t\tdouble\t\t__rest = (pp_info->inner_cost + pp_info->run_cost +\n"
    "\t\t\t\t\t\t\t\t pp_info->final_cost);\n\n"
    "\t\t\t\tpp_info->startup_cost = __s;\n"
    "\t\t\t\tif (__rest > 0.0)\n"
    "\t\t\t\t{\n"
    "\t\t\t\t\tdouble\t__scale = __rem / __rest;\n"
    "\t\t\t\t\tpp_info->inner_cost *= __scale;\n"
    "\t\t\t\t\tpp_info->run_cost *= __scale;\n"
    "\t\t\t\t\tpp_info->final_cost *= __scale;\n"
    "\t\t\t\t}\n"
    "\t\t\t\telse\n"
    "\t\t\t\t\tpp_info->run_cost = __rem;"
)

GEN_OLD = (
    r"double\s+__sum = \(pp_info->startup_cost \+\s*"
    r"pp_info->run_cost \+\s*pp_info->final_cost\);\s*"
    r"double\s+__scale = [^;]+;\s*"
    r"pp_info->startup_cost = __s;\s*"
    r"pp_info->run_cost \*= __scale;\s*"
    r"pp_info->final_cost \*= __scale;"
)
GEN_NEW = (
    "double\t\t__rem = __t - __s;\n"
    "\t\t\tdouble\t\t__rest = (pp_info->run_cost + pp_info->final_cost);\n\n"
    "\t\t\tpp_info->startup_cost = __s;\n"
    "\t\t\tif (__rest > 0.0)\n"
    "\t\t\t{\n"
    "\t\t\t\tdouble\t__scale = __rem / __rest;\n"
    "\t\t\t\tpp_info->run_cost *= __scale;\n"
    "\t\t\t\tpp_info->final_cost *= __scale;\n"
    "\t\t\t}\n"
    "\t\t\telse\n"
    "\t\t\t\tpp_info->run_cost = __rem;"
)

fix(SRC / "src/gpu_join.c", JOIN_OLD, JOIN_NEW, 1)
fix(SRC / "src/gpu_scan.c", GEN_OLD, GEN_NEW, 1)
fix(SRC / "src/gpu_preagg.c", GEN_OLD, GEN_NEW, 1)
print("patched segment distribution")
