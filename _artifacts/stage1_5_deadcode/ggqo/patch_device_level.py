#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第二步：让 device_map 支持"层级"，从而能区分嵌套查询里同号不同层的表。

问题
----
`relids` 是**按规划层级各自编号**的。嵌套查询里外层和内层的表都叫 `{1}`，
`scan:1=cpu` 会同时命中两张不同的表——TPC-DS q28/q44/q49/q67、TPC-H q22 因此无法决策。

第一步（`patch_device_log.py`）已经把真实的 `(optype, level, relids)` 打进日志，
层级 = 沿 `parent_root` 链的深度。本脚本让 GUC 也能表达这个层级。

新语法
------
    scan:1=cpu          旧写法，**任意层级**都匹配（保持向后兼容）
    scan@1:1=cpu        只匹配第 1 层的表 1
    join@0:2,3=gpu      只匹配第 0 层的连接 {2,3}

改动
----
  1. `PgStromDeviceMapEntry` 增加 `int level`（-1 表示不限层级）
  2. 解析器识别 `@<level>`
  3. 匹配时一并比较层级

用法：
    python src/ggqo/patch_device_level.py --src /home/xsy/GGQO/pg-strom-master
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARK = "GGQO_LEVEL"

STRUCT_OLD = """	int					optype;
	Bitmapset		   *relids;
	PgStromForceDevice	device;
} PgStromDeviceMapEntry;"""

STRUCT_NEW = """	int					optype;
	Bitmapset		   *relids;
	PgStromForceDevice	device;
	int					level;		/* GGQO_LEVEL: -1 = 不限层级 */
} PgStromDeviceMapEntry;"""

PARSE_OLD = """		optype = optype_from_name(q, (int) (colon - q));
		if (optype < 0)
			continue;"""
PARSE_NEW = """		{
			/* GGQO_LEVEL: 支持 optype@level:relids —— 用来看开嵌套查询的层级 */
			char	   *at = memchr(q, '@', (size_t) (colon - q));
			int			nlen = at ? (int) (at - q) : (int) (colon - q);

			optype = optype_from_name(q, nlen);
			if (optype < 0)
				continue;
			if (at)
				level = atoi(at + 1);
		}"""
# 注意：level 的默认值与解析在同一作用域，下面单独补声明

DECL_OLD = """		int			optype;
		PgStromForceDevice dev;
		Bitmapset  *relids = NULL;"""
DECL_NEW = """		int			optype;
		PgStromForceDevice dev;
		Bitmapset  *relids = NULL;
		int			level = -1;		/* GGQO_LEVEL */"""

ASSIGN_OLD = """		e->optype = optype;
		e->relids = relids;
		e->device = dev;"""
ASSIGN_NEW = """		e->optype = optype;
		e->relids = relids;
		e->device = dev;
		e->level = level;"""

MATCH_OLD = """			if (e->optype == optype && bms_equal(e->relids, relids))
			{
				result = e->device;
				break;
			}"""
MATCH_NEW = """			/*
			 * GGQO_LEVEL：层级也要相等才命中。
			 * e->level < 0 表示旧写法（没写 @level），对任意层级都生效。
			 */
			if (e->optype == optype &&
				(e->level < 0 || e->level == cur_level) &&
				bms_equal(e->relids, relids))
			{
				result = e->device;
				break;
			}"""

LEVEL_DECL_OLD = """	PgStromForceDevice result = pgstrom_force_device;
	List	   *entries;
	ListCell   *lc;

	if (relids != NULL && device_map_raw != NULL && device_map_raw[0] != '\\0')"""
LEVEL_DECL_NEW = """	PgStromForceDevice result = pgstrom_force_device;
	List	   *entries;
	ListCell   *lc;
	int			cur_level = 0;
	PlannerInfo *lc_root = root;

	/* GGQO_LEVEL: 先算出当前层级，匹配时要用 */
	while (lc_root != NULL && lc_root->parent_root != NULL)
	{
		lc_root = lc_root->parent_root;
		cur_level++;
	}

	if (relids != NULL && device_map_raw != NULL && device_map_raw[0] != '\\0')"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/xsy/GGQO/pg-strom-master")
    args = ap.parse_args()
    p = Path(args.src) / "src" / "main.c"
    if not p.is_file():
        raise SystemExit(f"找不到 {p}")

    t = p.read_text(encoding="utf-8")
    if MARK in t:
        print("  main.c: 已打过，跳过")
        return 0

    steps = [
        ("条目结构", STRUCT_OLD, STRUCT_NEW),
        ("解析器声明", DECL_OLD, DECL_NEW),
        ("解析器识别 @level", PARSE_OLD, PARSE_NEW),
        ("条目赋值", ASSIGN_OLD, ASSIGN_NEW),
        ("层级计算", LEVEL_DECL_OLD, LEVEL_DECL_NEW),
        ("匹配条件", MATCH_OLD, MATCH_NEW),
    ]
    for name, old, new in steps:
        if old not in t:
            print(f"  ! {name}：找不到锚点，中止（未写入任何改动）")
            return 1
        t = t.replace(old, new, 1)
        print(f"  {name}: 已更新")

    p.write_text(t, encoding="utf-8")
    print("\n  main.c 已写入。下一步 make && make install && restart_db.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
