#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A+：让 PG-Strom 的连接钩子尊重指定连接顺序。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
MAIN = SRC / "src/main.c"
HDR = SRC / "src/pg_strom.h"
JOIN = SRC / "src/gpu_join.c"


def patch(path: Path, old: str, new: str):
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise SystemExit(f"anchor count={text.count(old)} in {path}: {old[:60]}")
    path.write_text(text.replace(old, new), encoding="utf-8")


patch(MAIN,
      "PgStromForceDevice\tpgstrom_force_device = PGSTROM_FORCE_AUTO;",
      "PgStromForceDevice\tpgstrom_force_device = PGSTROM_FORCE_AUTO;\n"
      "/* GGQO_JOIN_ORDER：逗号分隔的 relid 序列，只允许其前缀连接关系走 GPU 连接 */\n"
      "char\t\t\t\t   *pgstrom_join_order = NULL;")

patch(MAIN,
      '\tDefineCustomBoolVariable("pg_strom.device_penalty",',
      '\tDefineCustomStringVariable("pg_strom.join_order",\n'
      '\t\t\t\t\t\t\t   "GGQO: allowed join order as comma separated relids",\n'
      '\t\t\t\t\t\t\t   NULL,\n'
      '\t\t\t\t\t\t\t   &pgstrom_join_order,\n'
      '\t\t\t\t\t\t\t   "",\n'
      '\t\t\t\t\t\t\t   PGC_USERSET,\n'
      '\t\t\t\t\t\t\t   GUC_NOT_IN_SAMPLE,\n'
      '\t\t\t\t\t\t\t   NULL, NULL, NULL);\n\n'
      '\tDefineCustomBoolVariable("pg_strom.device_penalty",')

patch(HDR,
      "extern PgStromForceDevice\tpgstrom_force_device;",
      "extern PgStromForceDevice\tpgstrom_force_device;\n"
      "extern char\t\t\t\t   *pgstrom_join_order;")

HELPER = """/*
 * GGQO_JOIN_ORDER：joinrel 必须是 pg_strom.join_order 的前缀并集才允许走 GPU 连接。
 */
static bool
pgstrom_join_order_allows(RelOptInfo *joinrel)
{
\tchar\t   *raw;
\tchar\t   *tok;
\tchar\t   *saveptr = NULL;
\tBitmapset  *prefix = NULL;
\tbool\t\tallowed = false;
\tint\t\t\tn = 0;

\tif (pgstrom_join_order == NULL || pgstrom_join_order[0] == '\\0')
\t\treturn true;

\traw = pstrdup(pgstrom_join_order);
\tfor (tok = strtok_r(raw, ",", &saveptr);
\t\t tok != NULL;
\t\t tok = strtok_r(NULL, ",", &saveptr))
\t{
\t\tint\t\t\trelid = atoi(tok);

\t\tif (relid <= 0)
\t\t\tbreak;
\t\tprefix = bms_add_member(prefix, relid);
\t\tn++;
\t\tif (n >= 2 && bms_equal(prefix, joinrel->relids))
\t\t{
\t\t\tallowed = true;
\t\t\tbreak;
\t\t}
\t}
\tbms_free(prefix);
\tpfree(raw);
\treturn allowed;
}

"""

patch(JOIN,
      "static void\nGpuJoinAddCustomPath(PlannerInfo *root,",
      HELPER + "static void\nGpuJoinAddCustomPath(PlannerInfo *root,")

patch(JOIN,
      "\t\t\t\t\t\t\t   extra);\n\t/* quick bailout if PG-Strom is not enabled */",
      "\t\t\t\t\t\t\t   extra);\n"
      "\tif (!pgstrom_join_order_allows(joinrel))\n"
      "\t\treturn;\n"
      "\t/* quick bailout if PG-Strom is not enabled */")

print("patched join order support")
