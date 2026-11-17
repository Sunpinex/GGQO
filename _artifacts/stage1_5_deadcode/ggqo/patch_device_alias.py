#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第三步：在注入日志里补上"关系名"，让 Python 侧能精确配对。

为什么还要这一步
----------------
前两步已经能给出 `(optype, level, relids)`，但那只是**编号**。
Python 手上的执行计划节点标的是**名字**（`Relation Name` / `Alias`），
两边对不上，仍然只能靠猜。

补上关系名之后，配对变成确定性的：

    日志：  GGQO_DEV optype=0 level=3 relids=(b 1) alias=store device=0
    计划：  "Relation Name": "store"  →  它就是 level=3 的 relids={1}

而且只需要解决**扫描**：连接/聚合的 relids 是由子节点的 relids 合并出来的
（`collect_ops` 里 `walk()` 的返回值），扫描对了，上层自然就对了。

只在 relids 恰好一个成员时才有唯一的关系名，所以只对单表算子输出 alias。

用法：
    python src/ggqo/patch_device_alias.py --src /home/xsy/GGQO/pg-strom-master
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARK = "GGQO_ALIAS"

OLD = """	if (device_log_enabled)
	{
		int			level = 0;
		PlannerInfo *r = root;

		while (r != NULL && r->parent_root != NULL)
		{
			r = r->parent_root;
			level++;
		}
		elog(LOG, "GGQO_DEV optype=%d level=%d relids=%s device=%d",
			 optype, level,
			 relids ? bmsToString(relids) : "(none)",
			 (int) result);
	}"""

NEW = """	if (device_log_enabled)
	{
		int			level = 0;
		PlannerInfo *r = root;
		const char *alias = "(none)";	/* GGQO_ALIAS */

		while (r != NULL && r->parent_root != NULL)
		{
			r = r->parent_root;
			level++;
		}

		/*
		 * GGQO_ALIAS：单表算子（扫描）才唯一的关系名。
		 * Python 侧拿它把计划节点与本行配对，不用再猜编号。
		 * 连接/聚合是多表，没有唯一名字，它们的 relids 由子节点合并得出。
		 */
		if (relids != NULL && bms_membership(relids) == BMS_SINGLETON)
		{
			int			relid = bms_singleton_member(relids);

			if (root != NULL && root->parse != NULL &&
				root->simple_rte_array != NULL &&
				relid > 0 && relid <= list_length(root->parse->rtable))
			{
				RangeTblEntry *rte = root->simple_rte_array[relid];

				if (rte != NULL && rte->eref != NULL &&
					rte->eref->aliasname != NULL)
					alias = rte->eref->aliasname;
			}
		}

		elog(LOG, "GGQO_DEV optype=%d level=%d relids=%s alias=%s device=%d",
			 optype, level,
			 relids ? bmsToString(relids) : "(none)",
			 alias,
			 (int) result);
	}"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/xsy/GGQO/pg-strom-master")
    args = ap.parse_args()
    p = Path(args.src) / "src" / "main.c"
    t = p.read_text(encoding="utf-8")
    if MARK in t:
        print("  main.c: 已打过，跳过")
        return 0
    if OLD not in t:
        print("  ! 找不到日志块锚点（第二步改过？），中止")
        return 1
    p.write_text(t.replace(OLD, NEW, 1), encoding="utf-8")
    print("  main.c: 日志已加入 alias 字段")
    print("  下一步 make && make install && restart_db.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
