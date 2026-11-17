#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：适配层自检日志与基数输入占位。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
MAIN = SRC / "src/main.c"
HDR = SRC / "src/pg_strom.h"
SCAN = SRC / "src/gpu_scan.c"
JOIN = SRC / "src/gpu_join.c"
PRE = SRC / "src/gpu_preagg.c"


def patch(path, old, new):
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise SystemExit(f"anchor count={text.count(old)} in {path}")
    path.write_text(text.replace(old, new), encoding="utf-8")


patch(MAIN,
      "char\t\t\t\t   *pgstrom_cost_override = NULL;",
      "char\t\t\t\t   *pgstrom_cost_override = NULL;\n"
      "/* GGQO_CARDINALITY：统一基数输入占位，当前仅登记，不参与代价计算 */\n"
      "char\t\t\t\t   *pgstrom_cardinality_override = NULL;")

patch(MAIN,
      '\tDefineCustomStringVariable("pg_strom.cost_override",',
      '\tDefineCustomStringVariable("pg_strom.cardinality_override",\n'
      '\t\t\t\t\t\t\t   "GGQO: reserved unified cardinality input",\n'
      '\t\t\t\t\t\t\t   NULL,\n'
      '\t\t\t\t\t\t\t   &pgstrom_cardinality_override,\n'
      '\t\t\t\t\t\t\t   "",\n'
      '\t\t\t\t\t\t\t   PGC_USERSET,\n'
      '\t\t\t\t\t\t\t   GUC_NOT_IN_SAMPLE,\n'
      '\t\t\t\t\t\t\t   NULL, NULL, NULL);\n\n'
      '\tDefineCustomStringVariable("pg_strom.cost_override",')

patch(HDR,
      "extern char\t\t\t\t   *pgstrom_cost_override;",
      "extern char\t\t\t\t   *pgstrom_cost_override;\n"
      "extern char\t\t\t\t   *pgstrom_cardinality_override;")

patch(SCAN,
      '\t\t\telog(LOG, "GGQO_COSTWRITE scan relids=%s startup=%.3f total=%.3f",',
      '\t\t\telog(LOG, "GGQO_COSTCHECK scan relids=%s sum=%.3f total=%.3f",\n'
      '\t\t\t\t bmsToString(baserel->relids),\n'
      '\t\t\t\t __s + pp_info->run_cost + pp_info->final_cost, __t);\n'
      '\t\t\telog(LOG, "GGQO_COSTWRITE scan relids=%s startup=%.3f total=%.3f",')

patch(JOIN,
      '\t\t\t\telog(LOG, "GGQO_COSTWRITE join relids=%s startup=%.3f total=%.3f",',
      '\t\t\t\telog(LOG, "GGQO_COSTCHECK join relids=%s sum=%.3f total=%.3f",\n'
      '\t\t\t\t\t bmsToString(join_rel->relids),\n'
      '\t\t\t\t\t __s + pp_info->inner_cost + pp_info->run_cost + pp_info->final_cost,\n'
      '\t\t\t\t\t __t);\n'
      '\t\t\t\telog(LOG, "GGQO_COSTWRITE join relids=%s startup=%.3f total=%.3f",')

patch(PRE,
      '\t\t\telog(LOG, "GGQO_COSTWRITE preagg relids=%s startup=%.3f total=%.3f",',
      '\t\t\telog(LOG, "GGQO_COSTCHECK preagg relids=%s sum=%.3f total=%.3f",\n'
      '\t\t\t\t bmsToString(con->input_rel->relids),\n'
      '\t\t\t\t __s + pp_info->run_cost + pp_info->final_cost, __t);\n'
      '\t\t\telog(LOG, "GGQO_COSTWRITE preagg relids=%s startup=%.3f total=%.3f",')

print("patched cost check and cardinality placeholder")
