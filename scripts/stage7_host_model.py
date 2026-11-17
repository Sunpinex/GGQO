#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 7：在宿主内按模型公式给 GPU 路径定价（GUC pg_strom.model_costs）。"""
from __future__ import annotations

from pathlib import Path

SRC = Path("/home/xsy/GGQO/pg-strom-master/src")
main_c = (SRC / "main.c").read_text(encoding="utf-8")
scan_c = (SRC / "gpu_scan.c").read_text(encoding="utf-8")
join_c = (SRC / "gpu_join.c").read_text(encoding="utf-8")
hdr = (SRC / "pg_strom.h").read_text(encoding="utf-8")

# 1) GUC 定义
if "pgstrom_model_costs" not in main_c:
    anchor = 'DefineCustomStringVariable("pg_strom.cost_override",'
    idx = main_c.index(anchor)
    ins = ('bool\t\t\t\t\tpgstrom_model_costs = false;\n\n')
    main_c = main_c[:idx] + ins + main_c[idx:]
    # 在 cost_override 定义之后追加 GUC
    end = main_c.index("DefineCustomStringVariable(\"pg_strom.join_order\"")
    guc = ('DefineCustomBoolVariable("pg_strom.model_costs",\n'
           '\t\t\t\t\t\t\t   "GGQO: price GPU paths with the stage7 cost model",\n'
           '\t\t\t\t\t\t\t   NULL,\n'
           '\t\t\t\t\t\t\t   &pgstrom_model_costs,\n'
           '\t\t\t\t\t\t\t   false,\n'
           '\t\t\t\t\t\t\t   PGC_USERSET,\n'
           '\t\t\t\t\t\t\t   GUC_NOT_IN_SAMPLE,\n'
           '\t\t\t\t\t\t\t   NULL, NULL, NULL);\n\n')
    main_c = main_c[:end] + guc + main_c[end:]

if "extern bool pgstrom_model_costs" not in hdr:
    anchor = "extern char\t\t\t\t   *pgstrom_cost_override;"
    if anchor not in hdr:
        anchor = "extern char *pgstrom_cost_override;"
    idx = hdr.index(anchor) + len(anchor)
    hdr = (hdr[:idx] + "\nextern bool\t\t\t\t\tpgstrom_model_costs;"
           + hdr[idx:])

# 2) 扫描路径定价
if "GGQO_MODEL scan" not in scan_c:
    anchor = "\tcpath->path.total_cost  = (pp_info->startup_cost +\n"
    idx = scan_c.index(anchor)
    block = """\tif (pgstrom_model_costs)
\t{
\t\tdouble\t__rows = Max(1.0, baserel->rows);
\t\tdouble\t__ms = 6.133 + 0.000943 * pow(__rows, 0.735);

\t\tcpath->path.startup_cost = 0.0;
\t\tcpath->path.total_cost = __ms / 0.0037;
\t\tpp_info->startup_cost = 0.0;
\t\tpp_info->run_cost = cpath->path.total_cost;
\t\tpp_info->final_cost = 0.0;
\t\telog(LOG, "GGQO_MODEL scan rows=%.0f ms=%.3f", __rows, __ms);
\t}
"""
    scan_c = scan_c[:idx] + block + scan_c[idx:]

# 3) 连接路径定价
if "GGQO_MODEL join" not in join_c:
    anchor = "\t\tcpath->path.total_cost = (pp_info->startup_cost +\n"
    idx = join_c.index(anchor)
    block = """\t\tif (pgstrom_model_costs)
\t\t{
\t\t\tdouble\t__rows = Max(1.0, inner_path->rows);
\t\t\tdouble\t__width = Max(8.0, (double)inner_path->pathtarget->width);
\t\t\tdouble\t__mib = (__rows * MAXALIGN((Size)__width + 32)) / (1024.0 * 1024.0);
\t\t\tdouble\t__ms = 98.29 + 5.09 * __mib;

\t\t\tcpath->path.startup_cost = 0.0;
\t\t\tcpath->path.total_cost = __ms / 0.0037;
\t\t\tpp_info->startup_cost = 0.0;
\t\t\tpp_info->run_cost = cpath->path.total_cost;
\t\t\tpp_info->final_cost = 0.0;
\t\t\telog(LOG, "GGQO_MODEL join rows=%.0f mib=%.2f ms=%.3f",
\t\t\t\t __rows, __mib, __ms);
\t\t}
"""
    join_c = join_c[:idx] + block + join_c[idx:]

(SRC / "main.c").write_text(main_c, encoding="utf-8")
(SRC / "gpu_scan.c").write_text(scan_c, encoding="utf-8")
(SRC / "gpu_join.c").write_text(join_c, encoding="utf-8")
(SRC / "pg_strom.h").write_text(hdr, encoding="utf-8")
print("patched host-side model costs")
