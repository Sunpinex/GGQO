#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 8：让 pg_strom.cardinality_override 生效。"""
from __future__ import annotations

from pathlib import Path

SRC = Path("/home/xsy/GGQO/pg-strom-master/src")
main_c = (SRC / "main.c").read_text(encoding="utf-8")
hdr = (SRC / "pg_strom.h").read_text(encoding="utf-8")
scan_c = (SRC / "gpu_scan.c").read_text(encoding="utf-8")
join_c = (SRC / "gpu_join.c").read_text(encoding="utf-8")

if "pgstrom_cardinality_lookup" not in main_c:
    anchor = "bool\npgstrom_cost_override_lookup("
    idx = main_c.index(anchor)
    func = '''/*
 * pgstrom_cardinality_lookup：解析 relids=rows;... 形式的基数覆盖。
 */
bool
pgstrom_cardinality_lookup(Bitmapset *relids, double *p_rows)
{
\tchar\t   *raw;
\tchar\t   *tok;
\tchar\t   *saveptr = NULL;

\tif (pgstrom_cardinality_override == NULL ||
\t\tpgstrom_cardinality_override[0] == '\\0')
\t\treturn false;
\traw = pstrdup(pgstrom_cardinality_override);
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
\t\t\t*p_rows = atof(eq + 1);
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
    main_c = main_c[:idx] + func + main_c[idx:]

if "pgstrom_cardinality_lookup" not in hdr:
    anchor = "extern char\t\t\t\t   *pgstrom_cardinality_override;"
    if anchor not in hdr:
        anchor = "extern char *pgstrom_cardinality_override;"
    idx = hdr.index(anchor) + len(anchor)
    hdr = (hdr[:idx] +
           "\nextern bool pgstrom_cardinality_lookup(Bitmapset *relids, double *p_rows);"
           + hdr[idx:])

if "GGQO_CARD scan" not in scan_c:
    anchor = "\t/* call the secondary hook */"
    idx = scan_c.index(anchor)
    block = '''\t{
\t\tdouble\t__rows;

\t\tif (pgstrom_cardinality_lookup(baserel->relids, &__rows))
\t\t{
\t\t\tbaserel->rows = __rows;
\t\t\telog(LOG, "GGQO_CARD scan relids=%s rows=%.0f",
\t\t\t\t bmsToString(baserel->relids), __rows);
\t\t}
\t}
'''
    scan_c = scan_c[:idx] + block + scan_c[idx:]

if "GGQO_CARD join" not in join_c:
    anchor = "\t/* calls secondary module if exists */"
    idx = join_c.index(anchor)
    block = '''\t{
\t\tdouble\t__rows;

\t\tif (pgstrom_cardinality_lookup(joinrel->relids, &__rows))
\t\t{
\t\t\tjoinrel->rows = __rows;
\t\t\telog(LOG, "GGQO_CARD join relids=%s rows=%.0f",
\t\t\t\t bmsToString(joinrel->relids), __rows);
\t\t}
\t}
'''
    join_c = join_c[:idx] + block + join_c[idx:]

(SRC / "main.c").write_text(main_c, encoding="utf-8")
(SRC / "pg_strom.h").write_text(hdr, encoding="utf-8")
(SRC / "gpu_scan.c").write_text(scan_c, encoding="utf-8")
(SRC / "gpu_join.c").write_text(join_c, encoding="utf-8")
print("patched cardinality override")
