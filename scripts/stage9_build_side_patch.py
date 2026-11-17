#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：join_build 指定构建侧 relids。"""
from __future__ import annotations

from pathlib import Path

SRC = Path("/home/xsy/GGQO/pg-strom-master/src")
main_c = (SRC / "main.c").read_text(encoding="utf-8")
hdr = (SRC / "pg_strom.h").read_text(encoding="utf-8")
join_c = (SRC / "gpu_join.c").read_text(encoding="utf-8")

# 移除上一版 join_direction 的交换块
old_swap = ('\n\tif (join_type == JOIN_INNER &&\n'
            '\t\tpgstrom_join_direction_is_swap(joinrel->relids))\n'
            '\t{\n'
            '\t\tRelOptInfo *__tmp = outerrel;\n'
            '\n'
            '\t\touterrel = innerrel;\n'
            '\t\tinnerrel = __tmp;\n'
            '\t\telog(LOG, "GGQO_DIR swap relids=%s",\n'
            '\t\t\t bmsToString(joinrel->relids));\n'
            '\t}')
join_c = join_c.replace(old_swap, "")

if "pgstrom_join_build" not in main_c:
    anchor = "char\t\t\t\t   *pgstrom_join_direction = NULL;"
    idx = main_c.index(anchor) + len(anchor)
    main_c = main_c[:idx] + "\nchar\t\t\t\t   *pgstrom_join_build = NULL;" + main_c[idx:]

    anchor = 'DefineCustomStringVariable("pg_strom.join_direction"'
    start = main_c.index(anchor)
    end = main_c.index(");", start) + 2
    guc = ('\n\n\tDefineCustomStringVariable("pg_strom.join_build",\n'
           '\t\t\t\t\t\t\t   "GGQO: specify build-side relids per join",\n'
           '\t\t\t\t\t\t\t   NULL,\n'
           '\t\t\t\t\t\t\t   &pgstrom_join_build,\n'
           '\t\t\t\t\t\t\t   "",\n'
           '\t\t\t\t\t\t\t   PGC_USERSET,\n'
           '\t\t\t\t\t\t\t   GUC_NOT_IN_SAMPLE,\n'
           '\t\t\t\t\t\t\t   NULL, NULL, NULL);')
    main_c = main_c[:end] + guc + main_c[end:]

    anchor = "bool\npgstrom_join_direction_is_swap("
    func = '''/*
 * pgstrom_join_build_lookup：relids=innerids;... 取指定构建侧。
 */
bool
pgstrom_join_build_lookup(Bitmapset *relids, Bitmapset **p_inner)
{
\tchar\t   *raw;
\tchar\t   *tok;
\tchar\t   *saveptr = NULL;

\tif (pgstrom_join_build == NULL || pgstrom_join_build[0] == '\\0')
\t\treturn false;
\traw = pstrdup(pgstrom_join_build);
\tfor (tok = strtok_r(raw, ";", &saveptr);
\t\t tok != NULL;
\t\t tok = strtok_r(NULL, ";", &saveptr))
\t{
\t\tchar\t   *eq = strchr(tok, '=');
\t\tchar\t   *ids;
\t\tchar\t   *idtok;
\t\tchar\t   *idsave = NULL;
\t\tchar\t   *inids;
\t\tchar\t   *insave = NULL;
\t\tBitmapset  *bm = NULL;
\t\tBitmapset  *in = NULL;

\t\tif (eq == NULL)
\t\t\tcontinue;
\t\t*eq = '\\0';
\t\tids = tok;
\t\tfor (idtok = strtok_r(ids, ",", &idsave);
\t\t\t idtok != NULL;
\t\t\t idtok = strtok_r(NULL, ",", &idsave))
\t\t\tbm = bms_add_member(bm, atoi(idtok));
\t\tinids = eq + 1;
\t\tfor (idtok = strtok_r(inids, ",", &insave);
\t\t\t idtok != NULL;
\t\t\t idtok = strtok_r(NULL, ",", &insave))
\t\t\tin = bms_add_member(in, atoi(idtok));
\t\tif (bms_equal(bm, relids))
\t\t{
\t\t\t*p_inner = in;
\t\t\tbms_free(bm);
\t\t\tpfree(raw);
\t\t\treturn true;
\t\t}
\t\tbms_free(bm);
\t\tbms_free(in);
\t}
\tpfree(raw);
\treturn false;
}

'''
    idx = main_c.index(anchor)
    main_c = main_c[:idx] + func + main_c[idx:]

if "pgstrom_join_build" not in hdr:
    anchor = "extern bool pgstrom_join_direction_is_swap(Bitmapset *relids);"
    idx = hdr.index(anchor) + len(anchor)
    hdr = (hdr[:idx] +
           "\nextern char\t\t\t\t   *pgstrom_join_build;"
           "\nextern bool pgstrom_join_build_lookup(Bitmapset *relids, Bitmapset **p_inner);" + hdr[idx:])

if "GGQO_BUILD" not in join_c:
    anchor = "\tif (!pgstrom_join_order_allows(joinrel))\n\t\treturn;"
    idx = join_c.index(anchor) + len(anchor)
    block = ('\n\tif (join_type == JOIN_INNER)\n'
             '\t{\n'
             '\t\tBitmapset  *__want = NULL;\n'
             '\n'
             '\t\tif (pgstrom_join_build_lookup(joinrel->relids, &__want))\n'
             '\t\t{\n'
             '\t\t\tif (!bms_equal(innerrel->relids, __want))\n'
             '\t\t\t{\n'
             '\t\t\t\tbms_free(__want);\n'
             '\t\t\t\treturn;\n'
             '\t\t\t}\n'
             '\t\t\tbms_free(__want);\n'
             '\t\t\telog(LOG, "GGQO_BUILD relids=%s inner=%s",\n'
             '\t\t\t\t bmsToString(joinrel->relids),\n'
             '\t\t\t\t bmsToString(innerrel->relids));\n'
             '\t\t}\n'
             '\t}')
    join_c = join_c[:idx] + block + join_c[idx:]

(SRC / "main.c").write_text(main_c, encoding="utf-8")
(SRC / "pg_strom.h").write_text(hdr, encoding="utf-8")
(SRC / "gpu_join.c").write_text(join_c, encoding="utf-8")
print("patched join_build")
