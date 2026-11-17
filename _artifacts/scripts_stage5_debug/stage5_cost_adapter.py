#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 5：代价写入适配层（扫描路径，GUC pg_strom.cost_override）。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
MAIN = SRC / "src/main.c"
HDR = SRC / "src/pg_strom.h"
SCAN = SRC / "src/gpu_scan.c"


def patch(path, old, new):
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise SystemExit(f"anchor count={text.count(old)} in {path}")
    path.write_text(text.replace(old, new), encoding="utf-8")


patch(MAIN,
      "char\t\t\t\t   *pgstrom_join_order = NULL;",
      "char\t\t\t\t   *pgstrom_join_order = NULL;\n"
      "/* GGQO_COSTWRITE：代价写入适配层，格式 scan:1=startup,total;join:1,2=... */\n"
      "char\t\t\t\t   *pgstrom_cost_override = NULL;")

patch(MAIN,
      '\tDefineCustomStringVariable("pg_strom.join_order",',
      '\tDefineCustomStringVariable("pg_strom.cost_override",\n'
      '\t\t\t\t\t\t\t   "GGQO: cost write adapter optype:relids=startup,total;...",\n'
      '\t\t\t\t\t\t\t   NULL,\n'
      '\t\t\t\t\t\t\t   &pgstrom_cost_override,\n'
      '\t\t\t\t\t\t\t   "",\n'
      '\t\t\t\t\t\t\t   PGC_USERSET,\n'
      '\t\t\t\t\t\t\t   GUC_NOT_IN_SAMPLE,\n'
      '\t\t\t\t\t\t\t   NULL, NULL, NULL);\n\n'
      '\tDefineCustomStringVariable("pg_strom.join_order",')

HELPER = """/*
 * GGQO_COSTWRITE：解析 pg_strom.cost_override，命中则返回该算子的目标代价。
 */
bool
pgstrom_cost_override_lookup(int optype, Bitmapset *relids,
\t\t\t\t\t\t\t double *startup, double *total)
{
\tchar\t   *raw;
\tchar\t   *tok;
\tchar\t   *saveptr = NULL;
\tbool\t\tfound = false;

\tif (pgstrom_cost_override == NULL || pgstrom_cost_override[0] == '\\0')
\t\treturn false;

\traw = pstrdup(pgstrom_cost_override);
\tfor (tok = strtok_r(raw, ";", &saveptr);
\t\t tok != NULL;
\t\t tok = strtok_r(NULL, ";", &saveptr))
\t{
\t\tchar\t   *eq = strchr(tok, '=');
\t\tchar\t   *colon;
\t\tchar\t   *ids;
\t\tchar\t   *idtok;
\t\tchar\t   *idsave = NULL;
\t\tBitmapset  *bm = NULL;
\t\tdouble\t\ts;
\t\tdouble\t\tt;
\t\tint\t\t\ttype;

\t\tif (eq == NULL)
\t\t\tcontinue;
\t\t*eq = '\\0';
\t\tcolon = strchr(tok, ':');
\t\tif (colon == NULL)
\t\t\tcontinue;
\t\t*colon = '\\0';
\t\tif (strcmp(tok, "scan") == 0)
\t\t\ttype = PGSTROM_OP_SCAN;
\t\telse if (strcmp(tok, "join") == 0)
\t\t\ttype = PGSTROM_OP_JOIN;
\t\telse if (strcmp(tok, "preagg") == 0)
\t\t\ttype = PGSTROM_OP_PREAGG;
\t\telse
\t\t\tcontinue;
\t\tif (type != optype)
\t\t\tcontinue;
\t\tids = colon + 1;
\t\tfor (idtok = strtok_r(ids, ",", &idsave);
\t\t\t idtok != NULL;
\t\t\t idtok = strtok_r(NULL, ",", &idsave))
\t\t\tbm = bms_add_member(bm, atoi(idtok));
\t\tif (sscanf(eq + 1, "%lf,%lf", &s, &t) == 2 && bms_equal(bm, relids))
\t\t{
\t\t\t*startup = s;
\t\t\t*total = t;
\t\t\tfound = true;
\t\t\tbms_free(bm);
\t\t\tbreak;
\t\t}
\t\tbms_free(bm);
\t}
\tpfree(raw);
\treturn found;
}

"""

patch(MAIN,
      "void\npgstrom_remember_custom_path(PlannerInfo *root,",
      HELPER + "void\npgstrom_remember_custom_path(PlannerInfo *root,")

patch(HDR,
      "extern char\t\t\t\t   *pgstrom_join_order;",
      "extern char\t\t\t\t   *pgstrom_join_order;\n"
      "extern char\t\t\t\t   *pgstrom_cost_override;\n"
      "extern bool pgstrom_cost_override_lookup(int optype, Bitmapset *relids,\n"
      "\t\t\t\t\t\t\t\t\t\t double *startup, double *total);")

patch(SCAN,
      "\tcpath->path.startup_cost = pp_info->startup_cost;\n"
      "\tcpath->path.total_cost  = (pp_info->startup_cost +\n"
      "\t\t\t\t\t\t\t   pp_info->run_cost +\n"
      "\t\t\t\t\t\t\t   pp_info->final_cost);",
      "\tcpath->path.startup_cost = pp_info->startup_cost;\n"
      "\tcpath->path.total_cost  = (pp_info->startup_cost +\n"
      "\t\t\t\t\t\t\t   pp_info->run_cost +\n"
      "\t\t\t\t\t\t\t   pp_info->final_cost);\n"
      "\t{\n"
      "\t\tdouble\t\t__s, __t;\n\n"
      "\t\tif (pgstrom_cost_override_lookup(PGSTROM_OP_SCAN, baserel->relids,\n"
      "\t\t\t\t\t\t\t\t\t\t &__s, &__t))\n"
      "\t\t{\n"
      "\t\t\tdouble\t\t__sum = (pp_info->startup_cost +\n"
      "\t\t\t\t\t\t\t pp_info->run_cost + pp_info->final_cost);\n"
      "\t\t\tdouble\t\t__scale = (__sum > 0.0) ? (__t - __s) / __sum : 1.0;\n\n"
      "\t\t\tpp_info->startup_cost = __s;\n"
      "\t\t\tpp_info->run_cost *= __scale;\n"
      "\t\t\tpp_info->final_cost *= __scale;\n"
      "\t\t\tcpath->path.startup_cost = __s;\n"
      "\t\t\tcpath->path.total_cost = __t;\n"
      "\t\t\telog(LOG, \"GGQO_COSTWRITE scan relids=%s startup=%.3f total=%.3f\",\n"
      "\t\t\t\t bmsToString(baserel->relids), __s, __t);\n"
      "\t\t}\n"
      "\t}")

print("patched cost adapter (scan)")
