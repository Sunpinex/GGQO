#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 11c：按融合边界控制融合（pg_strom.fusion_map）。

GUC 形式：relids=on|off;...，relids 为范围表编号，与 pg_strom.join_build 同口径。
命中则按值决定是否把输入子计划并入 GpuPreAgg；未命中时沿用全局 enable_fusion。
"""
from __future__ import annotations

from pathlib import Path

SRC = Path("/home/xsy/GGQO/pg-strom-master/src")
main_c = (SRC / "main.c").read_text(encoding="utf-8")
hdr = (SRC / "pg_strom.h").read_text(encoding="utf-8")
preagg_c = (SRC / "gpu_preagg.c").read_text(encoding="utf-8")

if "pgstrom_fusion_map" not in main_c:
    anchor = "char\t\t\t\t   *pgstrom_join_build = NULL;"
    idx = main_c.index(anchor) + len(anchor)
    main_c = main_c[:idx] + "\nchar\t\t\t\t   *pgstrom_fusion_map = NULL;" + main_c[idx:]

    anchor = 'DefineCustomStringVariable("pg_strom.join_build"'
    start = main_c.index(anchor)
    end = main_c.index(");", start) + 2
    guc = ('\n\n\tDefineCustomStringVariable("pg_strom.fusion_map",\n'
           '\t\t\t\t\t\t\t   "GGQO: allow or deny fusion per input relids",\n'
           '\t\t\t\t\t\t\t   NULL,\n'
           '\t\t\t\t\t\t\t   &pgstrom_fusion_map,\n'
           '\t\t\t\t\t\t\t   "",\n'
           '\t\t\t\t\t\t\t   PGC_USERSET,\n'
           '\t\t\t\t\t\t\t   GUC_NOT_IN_SAMPLE,\n'
           '\t\t\t\t\t\t\t   NULL, NULL, NULL);')
    main_c = main_c[:end] + guc + main_c[end:]

    anchor = "bool\npgstrom_join_direction_is_swap("
    func = '''/*
 * pgstrom_fusion_map_enabled：relids=on|off;... 决定该融合边界是否融合。
 * 命中按值返回；未命中沿用全局 pg_strom.enable_fusion。
 */
bool
pgstrom_fusion_map_enabled(Bitmapset *relids)
{
\tchar\t   *raw;
\tchar\t   *tok;
\tchar\t   *saveptr = NULL;

\tif (pgstrom_fusion_map == NULL || pgstrom_fusion_map[0] == '\\0')
\t\treturn pgstrom_enable_fusion;
\traw = pstrdup(pgstrom_fusion_map);
\tfor (tok = strtok_r(raw, ";", &saveptr);
\t\t tok != NULL;
\t\t tok = strtok_r(NULL, ";", &saveptr))
\t{
\t\tchar\t   *eq = strchr(tok, '=');
\t\tchar\t   *ids;
\t\tchar\t   *idtok;
\t\tchar\t   *idsave = NULL;
\t\tBitmapset  *bm = NULL;

\t\tif (eq == NULL)
\t\t\tcontinue;
\t\t*eq = '\\0';
\t\tids = tok;
\t\tfor (idtok = strtok_r(ids, ",", &idsave);
\t\t\t idtok != NULL;
\t\t\t idtok = strtok_r(NULL, ",", &idsave))
\t\t\tbm = bms_add_member(bm, atoi(idtok));
\t\tif (bms_equal(bm, relids))
\t\t{
\t\t\tbool\tresult = (strncmp(eq + 1, "on", 2) == 0);

\t\t\tbms_free(bm);
\t\t\tpfree(raw);
\t\t\treturn result;
\t\t}
\t\tbms_free(bm);
\t}
\tpfree(raw);
\treturn pgstrom_enable_fusion;
}

'''
    main_c = main_c[:main_c.index(anchor)] + func + main_c[main_c.index(anchor):]

if "pgstrom_fusion_map" not in hdr:
    anchor = "extern bool pgstrom_join_build_lookup(Bitmapset *relids, Bitmapset **p_inner);"
    idx = hdr.index(anchor) + len(anchor)
    hdr = (hdr[:idx] +
           "\nextern char\t\t\t\t   *pgstrom_fusion_map;"
           "\nextern bool pgstrom_fusion_map_enabled(Bitmapset *relids);" + hdr[idx:])

if "GGQO_FUSION_MAP" not in preagg_c:
    anchor = "\tif (!pgstrom_enable_fusion)\n\t\treturn;"
    replacement = ('\t/* GGQO_FUSION_MAP：按输入子计划的关系集合决定是否融合。 */\n'
                   '\tif (!pgstrom_fusion_map_enabled(input_rel->relids))\n'
                   '\t\treturn;')
    idx = preagg_c.index(anchor)
    preagg_c = preagg_c[:idx] + replacement + preagg_c[idx + len(anchor):]

(SRC / "main.c").write_text(main_c, encoding="utf-8")
(SRC / "pg_strom.h").write_text(hdr, encoding="utf-8")
(SRC / "gpu_preagg.c").write_text(preagg_c, encoding="utf-8")
print("patched fusion_map")
