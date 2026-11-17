#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A1 继续：记录 device_map 的**命中情况**（GGQO_HIT）。

解决什么问题
------------
校验 join/preagg 的 φ* 是否落地时，有两种解释无法区分：
    (a) 该决策点是**从未被选中的候选路径** → 计划不变是正常的；
    (b) **map 没匹配上**（relids/level 不对）→ 注入被静默忽略。

实测：6 条有 join→CPU 决策的查询里，只有 2 条观察到 GpuJoin 减少。
剩下的到底是 (a) 还是 (b)，必须分开。

做法
----
在 `pgstrom_resolve_device()` **命中 map 条目的那一刻**打一条日志：

    GGQO_HIT optype=<n> level=<n> relids=(b ...) device=<0|1|2>

于是：
  · 某条目**从未命中** → 它没有进入规划器 → 无效（(b) 或该点根本没被考虑）
  · 命中且 device=CPU → GPU 路径被阻断 → 该决策点**确实落地**

Python 侧把"发出的 map 条目"与"命中的条目"做集合比对，得到**命中率**。

用法：
    python src/ggqo/patch_device_hit.py --src /home/xsy/GGQO/pg-strom-master
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARK = "GGQO_HIT"

OLD = """			if (e->optype == optype &&
				(e->level < 0 || e->level == cur_level) &&
				bms_equal(e->relids, relids))
			{
				result = e->device;
				break;
			}"""

NEW = """			if (e->optype == optype &&
				(e->level < 0 || e->level == cur_level) &&
				bms_equal(e->relids, relids))
			{
				result = e->device;
				/*
				 * GGQO_HIT：记录 map 条目**被命中**。
				 *
				 * 与 GGQO_DEV 的区别：GGQO_DEV 是每个候选路径都会打，
				 * 而 GGQO_HIT 只在真正匹配到 map 条目时打。
				 * 因此"发出的条目是否被命中"可以直接判断注入有没有进入规划器——
				 * 未命中的条目等于没写。
				 */
				if (device_log_enabled)
					elog(LOG, "GGQO_HIT optype=%d level=%d relids=%s device=%d",
						 optype, cur_level,
						 relids ? bmsToString(relids) : "(none)",
						 (int) e->device);
				break;
			}"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/xsy/GGQO/pg-strom-master")
    args = ap.parse_args()
    p = Path(args.src) / "src" / "main.c"
    t = p.read_text(encoding="utf-8")
    if MARK in t:
        print("  已打过补丁，跳过")
        return 0
    assert OLD in t, "main.c: map 命中分支锚点未找到"
    p.write_text(t.replace(OLD, NEW, 1), encoding="utf-8")
    print("  main.c: GGQO_HIT 日志已加")
    print("  下一步 make && make install && restart_db.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
