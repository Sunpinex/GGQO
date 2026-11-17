#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""让 C 侧的 GGQO_DEV 日志带上**行数与行宽**，使模型能按决策点直接算代价。

为什么需要
----------
Python 侧一直从执行计划里推 relids 来生成 device_map，但 PG-Strom 内部用的是
**规划器 joinrel 的位图**，两套编号对不上。实测（2026-11-09）：

    q02 我们发:  preagg@0:11 ; join@0:11 ; join@0:3,11
    PG-Strom 问: join level=0 relids=(3 4 5 6)

匹配失败 → 整条 map 被**静默忽略** → 所有 L2/L3/L4 测量其实测的都是原生。

修法：让 PG-Strom 在日志里把每个决策点的 `rows` 和 `width` 也报出来。
这样 Python 侧拿到的是（optype, level, relids, rows, width）完整元组，
可以**直接按决策点算代价**，不再需要和计划节点对齐。

改动
----
1. `pgstrom_resolve_device` 增加 `double rows, int width` 两个参数
2. elog 增加 `rows=%.0f width=%d`
3. 三个调用点各自传入所属 RelOptInfo 的 rows / reltarget->width
4. 头文件同步

用法：
    python src/ggqo/patch_device_stat.py --src /home/xsy/GGQO/pg-strom-master
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARK = "GGQO_STAT"


def patch_main(p: Path) -> bool:
    t = p.read_text(encoding="utf-8")
    if MARK in t:
        return False
    old_sig = "pgstrom_resolve_device(int optype, Bitmapset *relids, PlannerInfo *root)\n"
    new_sig = ("pgstrom_resolve_device(int optype, Bitmapset *relids, PlannerInfo *root,\n"
               "\t\t\t\t\t   double rows, int width)\t/* GGQO_STAT */\n")
    assert old_sig in t, "main.c: 函数签名锚点未找到"
    t = t.replace(old_sig, new_sig, 1)

    old_log = ('\t\telog(LOG, "GGQO_DEV optype=%d level=%d relids=%s alias=%s device=%d",\n'
               "\t\t\t optype, level,\n"
               '\t\t\t relids ? bmsToString(relids) : "(none)",\n'
               "\t\t\t alias,\n"
               "\t\t\t (int) result);")
    new_log = ('\t\t/* GGQO_STAT: 带上行数与行宽，Python 侧按决策点直接算代价 */\n'
               '\t\telog(LOG, "GGQO_DEV optype=%d level=%d relids=%s alias=%s device=%d"\n'
               '"\t\t\t rows=%.0f width=%d",\n'
               "\t\t\t optype, level,\n"
               '\t\t\t relids ? bmsToString(relids) : "(none)",\n'
               "\t\t\t alias,\n"
               "\t\t\t (int) result,\n"
               "\t\t\t rows, width);")
    assert old_log in t, "main.c: elog 锚点未找到"
    t = t.replace(old_log, new_log, 1)
    p.write_text(t, encoding="utf-8")
    return True


def patch_header(p: Path) -> bool:
    t = p.read_text(encoding="utf-8")
    old = ("extern PgStromForceDevice pgstrom_resolve_device(int optype, Bitmapset *relids,"
           " PlannerInfo *root);")
    new = ("extern PgStromForceDevice pgstrom_resolve_device(int optype, Bitmapset *relids,\n"
           "\t\t\t\t\t\t\t\t\t\t\t   PlannerInfo *root,\n"
           "\t\t\t\t\t\t\t\t\t\t\t   double rows, int width);\t/* GGQO_STAT */")
    assert old in t, "pg_strom.h: 声明锚点未找到"
    p.write_text(t.replace(old, new, 1), encoding="utf-8")
    return True


CALLS = [
    ("gpu_scan.c",
     "pgstrom_resolve_device(PGSTROM_OP_SCAN, baserel->relids, root)",
     "pgstrom_resolve_device(PGSTROM_OP_SCAN, baserel->relids, root,\n"
     "\t\t\t\t\t\t   baserel->rows, baserel->reltarget->width)"),
    ("gpu_join.c",
     "pgstrom_resolve_device(PGSTROM_OP_JOIN, join_rel->relids, root)",
     "pgstrom_resolve_device(PGSTROM_OP_JOIN, join_rel->relids, root,\n"
     "\t\t\t\t\t\t   join_rel->rows, join_rel->reltarget->width)"),
    ("gpu_preagg.c",
     "pgstrom_resolve_device(PGSTROM_OP_PREAGG, input_rel->relids, root)",
     "pgstrom_resolve_device(PGSTROM_OP_PREAGG, input_rel->relids, root,\n"
     "\t\t\t\t\t\t   input_rel->rows, input_rel->reltarget->width)"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/xsy/GGQO/pg-strom-master")
    args = ap.parse_args()
    d = Path(args.src) / "src"

    if patch_main(d / "main.c"):
        print("  main.c: 已加 rows/width 参数与日志字段")
    if patch_header(d / "pg_strom.h"):
        print("  pg_strom.h: 声明已同步")
    for fname, old, new in CALLS:
        f = d / fname
        t = f.read_text(encoding="utf-8")
        if new in t:
            continue
        if old not in t:
            print(f"  ! {fname}: 调用点锚点未找到")
            continue
        f.write_text(t.replace(old, new, 1), encoding="utf-8")
        print(f"  {fname}: 调用点已传入 rows/width")
    print("  下一步 make && make install && restart_db.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
