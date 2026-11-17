#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""细粒度注入补丁：GUC `pg_strom.device_map`，实现逐算子设备指派。

必须在 patch_pgstrom.py 之后应用（依赖它建立的 PgStromForceDevice）。

GUC 格式（注意分隔符）
----------------------
    SET pg_strom.device_map = 'scan:1=cpu; preagg:1,2=cpu';

**条目之间用分号，relid 之间用逗号。**

这一点踩过坑：最初两类都用逗号，于是 `preagg:1,2=cpu` 被切成了
`preagg:1` 和 `2=cpu` 两段，都解析失败 → 映射表为空 → 守卫永不触发。
表现是"设置了但毫无效果"，极难查。

算子标识
--------
    (类型, relids)
    类型 ∈ scan / join / preagg
    relids 来自 RelOptInfo->relids，由 SQL 的 FROM 顺序决定，
    与规划器的枚举顺序无关，因此可以当稳定标识。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

SRC = Path(os.environ.get("GGQO_PGSTROM_SRC", "/opt/pg-strom-master/src"))

HEADER_DECL = """
/* ---- 细粒度设备指派（本项目新增） ---- */

#define PGSTROM_OP_SCAN     0
#define PGSTROM_OP_JOIN     1
#define PGSTROM_OP_PREAGG   2

extern PgStromForceDevice pgstrom_resolve_device(int optype, Bitmapset *relids);
"""

HEADER_IMPL = """
/* ---- 细粒度设备指派（本项目新增） ---- */

typedef struct
{
	int					optype;
	Bitmapset		   *relids;
	PgStromForceDevice	device;
} PgStromDeviceMapEntry;

/* GUC 持有的字符串，只记指针，绝不 pstrdup —— hook 里 palloc 会崩 */
static char *device_map_raw = NULL;

static int
optype_from_name(const char *s, int len)
{
	if (len == 4 && strncmp(s, "scan", 4) == 0)
		return PGSTROM_OP_SCAN;
	if (len == 4 && strncmp(s, "join", 4) == 0)
		return PGSTROM_OP_JOIN;
	if (len == 6 && strncmp(s, "preagg", 6) == 0)
		return PGSTROM_OP_PREAGG;
	return -1;
}

/*
 * 解析 'scan:1=cpu; preagg:1,2=cpu'，返回本次调用新建的 List。
 *
 * 调用方必须在同一次调用内释放（free_device_map）。
 * 绝不缓存：palloc 的内存属于当前上下文，跨调用持有会变成悬空指针，
 * 实测会触发堆损坏（SIGABRT）。
 */
static List *
parse_device_map(const char *raw)
{
	List	   *entries = NIL;
	char	   *buf;
	char	   *saveptr = NULL;
	char	   *tok;

	if (raw == NULL || raw[0] == '\\0')
		return NIL;

	buf = pstrdup(raw);
	/* 条目分隔符是分号；relid 之间才是逗号 */
	for (tok = strtok_r(buf, ";", &saveptr); tok != NULL;
		 tok = strtok_r(NULL, ";", &saveptr))
	{
		char	   *q = tok;
		char	   *colon;
		char	   *equal;
		char	   *rp;
		int			optype;
		PgStromForceDevice dev;
		Bitmapset  *relids = NULL;
		PgStromDeviceMapEntry *e;

		while (*q == ' ' || *q == '\\t')
			q++;
		colon = strchr(q, ':');
		equal = strchr(q, '=');
		if (colon == NULL || equal == NULL || equal < colon)
			continue;
		optype = optype_from_name(q, (int) (colon - q));
		if (optype < 0)
			continue;
		if (strncmp(equal + 1, "cpu", 3) == 0)
			dev = PGSTROM_FORCE_CPU;
		else if (strncmp(equal + 1, "gpu", 3) == 0)
			dev = PGSTROM_FORCE_GPU;
		else
			continue;
		for (rp = colon + 1; rp < equal; )
		{
			char	   *end;
			long		v;

			while (rp < equal && (*rp == ' ' || *rp == ','))
				rp++;
			if (rp >= equal)
				break;
			v = strtol(rp, &end, 10);
			if (end == rp)
				break;
			relids = bms_add_member(relids, (int) v);
			rp = end;
		}
		if (relids == NULL)
			continue;
		e = palloc(sizeof(PgStromDeviceMapEntry));
		e->optype = optype;
		e->relids = relids;
		e->device = dev;
		entries = lappend(entries, e);
	}
	pfree(buf);
	return entries;
}

static void
free_device_map(List *entries)
{
	ListCell   *lc;

	foreach(lc, entries)
	{
		PgStromDeviceMapEntry *e = lfirst(lc);

		if (e->relids)
			bms_free(e->relids);
		pfree(e);
	}
	list_free(entries);
}

/*
 * 查询某算子应使用的设备：先查 map，未命中则退回全局 force_device。
 *
 * 匹配用 bms_equal（完全相等）而非子集判断：用子集的话，
 * {1} 的配置会误命中 {1,2} 的连接，指派就错位了。
 */
PgStromForceDevice
pgstrom_resolve_device(int optype, Bitmapset *relids)
{
	PgStromForceDevice result = pgstrom_force_device;
	List	   *entries;
	ListCell   *lc;

	if (relids == NULL || device_map_raw == NULL || device_map_raw[0] == '\\0')
		return result;

	entries = parse_device_map(device_map_raw);
	foreach(lc, entries)
	{
		PgStromDeviceMapEntry *e = lfirst(lc);

		if (e->optype == optype && bms_equal(e->relids, relids))
		{
			result = e->device;
			break;
		}
	}
	free_device_map(entries);
	return result;
}

static void
assign_device_map(const char *newval, void *extra)
{
	device_map_raw = (char *) newval;
}

void
pgstrom_init_device_map_guc(void)
{
	DefineCustomStringVariable("pg_strom.device_map",
							   "Per-operator device assignment",
							   "Entries separated by ';', relids by ',': "
							   "scan:1=cpu; preagg:1,2=cpu",
							   &device_map_raw,
							   "",
							   PGC_USERSET,
							   GUC_NOT_IN_SAMPLE,
							   NULL, assign_device_map, NULL);
}
"""

# 三个守卫：文件、函数名（None 表示 scan 的特殊片段）、算子类型、relids 表达式
GUARDS = [
    ("gpu_scan.c", None, "PGSTROM_OP_SCAN", "baserel->relids"),
    ("gpu_join.c", "tryAddSimpleGpuJoinPath", "PGSTROM_OP_JOIN", "join_rel->relids"),
    ("gpu_preagg.c", "tryGpuPreAggAddCustomPath", "PGSTROM_OP_PREAGG",
     "input_rel->relids"),
]


def patch_header() -> None:
    p = SRC / "pg_strom.h"
    t = p.read_text(encoding="utf-8", errors="surrogateescape")
    if "pgstrom_resolve_device" in t:
        print("  pg_strom.h 已有声明，跳过")
        return
    anchor = "extern PgStromForceDevice	pgstrom_force_device;"
    if anchor not in t:
        print("  ! pg_strom.h 缺少锚点（需先跑 patch_pgstrom.py）")
        return
    t = t.replace(anchor, anchor + "\n" + HEADER_DECL, 1)
    t = t.replace("extern void pgstrom_init_force_device_guc(void);",
                  "extern void pgstrom_init_force_device_guc(void);\n"
                  "extern void pgstrom_init_device_map_guc(void);", 1)
    p.write_text(t, encoding="utf-8", errors="surrogateescape")
    print("  pg_strom.h 已加声明")


def patch_main() -> None:
    p = SRC / "main.c"
    t = p.read_text(encoding="utf-8", errors="surrogateescape")
    if "PgStromDeviceMapEntry" in t:
        print("  main.c 已实现，跳过")
        return
    anchor = "pgstrom_init_force_device_guc(void)"
    idx = t.find(anchor)
    if idx < 0:
        print("  ! main.c 缺少锚点（需先跑 patch_pgstrom.py）")
        return
    start = t.rfind("\nvoid", 0, idx)
    start = start + 1 if start != -1 else idx
    t = t[:start] + HEADER_IMPL + "\n" + t[start:]
    t = t.replace("pgstrom_init_force_device_guc();",
                  "pgstrom_init_force_device_guc();\n\tpgstrom_init_device_map_guc();", 1)
    p.write_text(t, encoding="utf-8", errors="surrogateescape")
    print("  main.c 已加实现并注册 GUC")


def upgrade_guards() -> None:
    """把 CPU 守卫从 force_device 改为 resolve_device。

    只改 CPU 守卫，不动 GPU 加价 —— 加价按路径重复叠加会让
    force_device=gpu 反而退化成 CPU 计划（实测过），故保持全局开关。
    """
    for fname, func, optype, relids in GUARDS:
        p = SRC / fname
        t = p.read_text(encoding="utf-8", errors="surrogateescape")
        if "pgstrom_resolve_device" in t:
            print(f"  {fname} 已是 resolve_device，跳过")
            continue
        if func:
            old = (f"\t/* force-cpu guard: {func} */\n"
                   "\tif (pgstrom_force_device == PGSTROM_FORCE_CPU)\n"
                   "\t\treturn;")
            new = (f"\t/* force-cpu guard: {func} */\n"
                   f"\tif (pgstrom_resolve_device({optype}, {relids})\n"
                   "\t\t== PGSTROM_FORCE_CPU)\n"
                   "\t\treturn;")
        else:
            old = ("\tif (pgstrom_force_device == PGSTROM_FORCE_CPU)\n"
                   "\t\treturn;\n"
                   "\tif (pp_info->host_quals == NIL)")
            new = (f"\tif (pgstrom_resolve_device({optype}, {relids})\n"
                   "\t\t== PGSTROM_FORCE_CPU)\n"
                   "\t\treturn;\n"
                   "\tif (pp_info->host_quals == NIL)")
        if old not in t:
            print(f"  ! {fname} 找不到守卫片段")
            continue
        t = t.replace(old, new, 1)
        p.write_text(t, encoding="utf-8", errors="surrogateescape")
        print(f"  {fname} 守卫已升级")


def main() -> int:
    print("=" * 60)
    print("打细粒度注入补丁（pg_strom.device_map）")
    print("=" * 60)
    patch_header()
    patch_main()
    upgrade_guards()
    return 0


if __name__ == "__main__":
    sys.exit(main())
