#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：join_direction 交换构建侧。"""
from __future__ import annotations

from pathlib import Path

SRC = Path("/home/xsy/GGQO/pg-strom-master/src")
main_c = (SRC / "main.c").read_text(encoding="utf-8")
hdr = (SRC / "pg_strom.h").read_text(encoding="utf-8")
join_c = (SRC / "gpu_join.c").read_text(encoding="utf-8")

if "pgstrom_join_direction" not in main_c:
    anchor = "char\t\t\t\t   *pgstrom_join_order = NULL;"
    idx = main_c.index(anchor) + len(anchor)
    main_c = main_c[:idx] + "\nchar\t\t\t\t   *pgstrom_join_direction = NULL;" + main_c[idx:]

    anchor = 'DefineCustomStringVariable("pg_strom.join_order"'
    start = main_c.index(anchor)
    end = main_c.index(");", start) + 2
    guc = ('\n\n\tDefineCustomStringVariable("pg_strom.join_direction",\n'
           '\t\t\t\t\t\t\t   "GGQO: swap build side for specified join relids",\n'
           '\t\t\t\t\t\t\t   NULL,\n'
           '\t\t\t\t\t\t\t   &pgstrom_join_direction,\n'
           '\t\t\t\t\t\t\t   "",\n'
           '\t\t\t\t\t\t\t   PGC_USERSET,\n'
           '\t\t\t\t\t\t\t   GUC_NOT_IN_SAMPLE,\n'
           '\t\t\t\t\t\t\t   NULL, NULL, NULL);')
    main_c = main_c[:end] + guc + main_c[end:]

    anchor = "bool\npgstrom_cardinality_lookup("
    func = '''/*
 * pgstrom_join_direction_is_swap：relids=swap;... 判断是否交换构建侧。
 */
bool
pgstrom_join_direction_is_swap(Bitmapset *relids)
{
\tchar\t   *raw;
\tchar\t   *tok;
\tchar\t   *saveptr = NULL;

\tif (pgstrom_join_direction == NULL || pgstrom_join_direction[0] == '\\0')
\t\treturn false;
\traw = pstrdup(pgstrom_join_direction);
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
\t\tif (bms_equal(bm, relids) && strncmp(eq + 1, "swap", 4) == 0)
\t\t{
\t\t\tbms_free(bm);
\t\t\tpfree(raw);
\t\t\treturn true;
\t\t}
\t\tbms_free(bm);
\t}
\tpfree(raw);
\treturn false;
}

'''
    main_c = main_c[:main_c.index(anchor)] + func + main_c[main_c.index(anchor):]

if "pgstrom_join_direction" not in hdr:
    anchor = "extern char\t\t\t\t   *pgstrom_join_order;"
    idx = hdr.index(anchor) + len(anchor)
    hdr = (hdr[:idx] +
           "\nextern char\t\t\t\t   *pgstrom_join_direction;"
           "\nextern bool pgstrom_join_direction_is_swap(Bitmapset *relids);" + hdr[idx:])

if "GGQO_DIR swap" not in join_c:
    anchor = "\tif (!pgstrom_join_order_allows(joinrel))\n\t\treturn;"
    idx = join_c.index(anchor) + len(anchor)
    swap = ('\n\tif (join_type == JOIN_INNER &&\n'
            '\t\tpgstrom_join_direction_is_swap(joinrel->relids))\n'
            '\t{\n'
            '\t\tRelOptInfo *__tmp = outerrel;\n'
            '\n'
            '\t\touterrel = innerrel;\n'
            '\t\tinnerrel = __tmp;\n'
            '\t\telog(LOG, "GGQO_DIR swap relids=%s",\n'
            '\t\t\t bmsToString(joinrel->relids));\n'
            '\t}')
    join_c = join_c[:idx] + swap + join_c[idx:]

(SRC / "main.c").write_text(main_c, encoding="utf-8")
(SRC / "pg_strom.h").write_text(hdr, encoding="utf-8")
(SRC / "gpu_join.c").write_text(join_c, encoding="utf-8")
print("patched join_direction")
