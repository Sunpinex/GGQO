#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 3 补丁：强制 GPU 时改为抬高 CPU 竞争路径的代价。

修正点（对照清单阶段 3）：
  1. 删除“给目标 GPU 路径减 disable_cost”的反向做法；
  2. 目标 GPU 时，对同层非 CustomScan 路径加 disable_cost 惩罚；
  3. 扫描、连接、预聚合三个入口都接入；
  4. 惩罚是幂等的：已带 disable_cost 的路径不重复加。
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
FILES = {name: SRC / "src" / name for name in
         ("gpu_scan.c", "gpu_join.c", "gpu_preagg.c", "main.c", "pg_strom.h")}


def read(name):
    return FILES[name].read_text(encoding="utf-8").splitlines(keepends=True)


def write(name, lines):
    FILES[name].write_text("".join(lines), encoding="utf-8")


def find(lines, needle, start=0):
    for i in range(start, len(lines)):
        if needle in lines[i]:
            return i
    raise SystemExit(f"anchor not found: {needle}")


def remove_block(lines, needle, extra_until):
    i = find(lines, needle)
    j = i
    while extra_until not in lines[j]:
        j += 1
        if j - i > 8:
            raise SystemExit(f"block too long at {needle}")
    return lines[:i] + [f"\t\t/* GGQO_FORCE: 目标 GPU 时改由钩子抬高 CPU 竞争路径 */\n"] + lines[j + 1:]


def patch_scan():
    lines = read("gpu_scan.c")
    lines = remove_block(lines, "pgstrom_force_device == PGSTROM_FORCE_GPU",
                         "disable_cost);")
    i = find(lines, "__gpuScanAddCustomPath(root,")
    j = find(lines, "scan_rels);", i)
    insert = [
        "\t\t\tif (pgstrom_resolve_device(PGSTROM_OP_SCAN, baserel->relids, root,\n",
        "\t\t\t\t\t\t\t\t   baserel->rows, baserel->reltarget->width)\n",
        "\t\t\t\t== PGSTROM_FORCE_GPU)\n",
        "\t\t\t\tpgstrom_penalize_cpu_paths(baserel);\n",
    ]
    lines = lines[:j + 1] + insert + lines[j + 1:]
    write("gpu_scan.c", lines)


def patch_join():
    lines = read("gpu_join.c")
    lines = remove_block(lines, "pgstrom_force_device == PGSTROM_FORCE_GPU",
                         "disable_cost);")
    i = find(lines, "inner_pathlist = innerrel->partial_pathlist;")
    j = find(lines, "\t}\n", i)          # close of for-loop
    k = find(lines, "}\n", j)            # close of hook function
    insert = [
        "\tif (pgstrom_resolve_device(PGSTROM_OP_JOIN, joinrel->relids, root,\n",
        "\t\t\t\t\t\t\t   joinrel->rows, joinrel->reltarget->width)\n",
        "\t\t== PGSTROM_FORCE_GPU)\n",
        "\t\tpgstrom_penalize_cpu_paths(joinrel);\n",
    ]
    lines = lines[:k] + insert + lines[k:]
    write("gpu_join.c", lines)


def patch_preagg():
    lines = read("gpu_preagg.c")
    i = find(lines, "tryGpuPreAggAddCustomPath(root,")
    j = find(lines, "extra);", i)
    insert = [
        "\t\t\t\tif (pgstrom_resolve_device(PGSTROM_OP_PREAGG, input_rel->relids, root,\n",
        "\t\t\t\t\t\t\t\t\t   input_rel->rows, input_rel->reltarget->width)\n",
        "\t\t\t\t\t== PGSTROM_FORCE_GPU)\n",
        "\t\t\t\t\tpgstrom_penalize_cpu_paths(upper_rel);\n",
    ]
    lines = lines[:j + 1] + insert + lines[j + 1:]
    write("gpu_preagg.c", lines)


HELPER = '''
extern void set_cheapest(RelOptInfo *parent_rel);

/*
 * GGQO_FORCE：目标 GPU 时抬高同层 CPU 竞争路径的代价。
 *
 * 反方向（给 GPU 路径减 disable_cost）会把 GPU 做成近乎免费，扭曲并行与
 * 结构选择。disable_cost 是惩罚语义，不是删除：若某层只剩 CPU 路径，
 * 规划器仍会采用它。重复调用不会叠加：已带 disable_cost 的路径直接跳过。
 */
void
pgstrom_penalize_cpu_paths(RelOptInfo *rel)
{
\tListCell   *lc;
\tbool\t\tchanged = false;

\tif (rel == NULL)
\t\treturn;

\tforeach(lc, rel->pathlist)
\t{
\t\tPath\t   *p = (Path *) lfirst(lc);

\t\tif (p->pathtype == T_CustomScan || p->total_cost >= disable_cost)
\t\t\tcontinue;
\t\tp->startup_cost += disable_cost;
\t\tp->total_cost += disable_cost;
\t\tchanged = true;
\t}
\tforeach(lc, rel->partial_pathlist)
\t{
\t\tPath\t   *p = (Path *) lfirst(lc);

\t\tif (p->pathtype == T_CustomScan || p->total_cost >= disable_cost)
\t\t\tcontinue;
\t\tp->startup_cost += disable_cost;
\t\tp->total_cost += disable_cost;
\t\tchanged = true;
\t}
\tif (changed)
\t\tset_cheapest(rel);
}
'''


def patch_main():
    lines = read("main.c")
    i = find(lines, "pgstrom_device_penalty_cost(int optype")
    j = find(lines, "return 0.0;", i)
    k = find(lines, "}", j)
    lines = lines[:k + 1] + [HELPER] + lines[k + 1:]
    write("main.c", lines)


def patch_header():
    lines = read("pg_strom.h")
    i = find(lines, "extern bool pgstrom_enable_fusion;")
    lines = lines[:i + 1] + ["extern void pgstrom_penalize_cpu_paths(RelOptInfo *rel);\n"] + lines[i + 1:]
    write("pg_strom.h", lines)


def main() -> int:
    patch_scan()
    patch_join()
    patch_preagg()
    patch_main()
    patch_header()
    print("patched:", ", ".join(sorted(FILES)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
