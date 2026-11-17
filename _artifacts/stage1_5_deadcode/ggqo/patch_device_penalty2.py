#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A2 修正：软模式下对"目标 CPU"的路径**阻止登记**（方案 §2.5 的关键一条）。

方案原文
--------
> 目标版本维护"已注入 GPU 子路径"的内部登记；上游算子会按关系集合把已登记的
> GPU 子路径取回，并可能融合进自己的 GPU 计划——**因此仅从候选列表删除该路径无效，
> 必须在「登记」环节阻止**。

实测（2026-11-09，A2 第一版）
----------------------------
只加代价惩罚、不阻止登记时，靶心上模式①比模式②**慢 1.68 倍**，且比原生慢 21%：

    T05  原生 968  L3硬 628  L3软 1424   （软/硬 = 2.27）

原因是：被惩罚的 GPU 路径仍被 `pgstrom_remember_custom_path()` 记进侧表，
上游算子把它取回并融合，惩罚对最终计划因此失效。

本补丁
------
软模式（`pg_strom.device_penalty=on`）下，若该路径的目标设备是 CPU：
  · **跳过 `pgstrom_remember_custom_path()`**（阻止上游取回/融合）
  · 仍照常 `add_path()`（保留代价竞争语义）

这才是 §2.5 要求的"模式①：仅施加代价惩罚、由优化器按代价自然选出"。

用法：
    python src/ggqo/patch_device_penalty2.py --src /home/xsy/GGQO/pg-strom-master
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARK = "GGQO_PENALTY_REG"

SCAN_OLD = """	if (pp_info->host_quals == NIL)
		pgstrom_remember_custom_path(root, baserel, cpath, parallel_nworkers > 0);"""
SCAN_NEW = """	/* GGQO_PENALTY_REG：目标 CPU 时阻止登记，否则上游会把该 GPU 路径取回融合
	 * （§2.5："仅从候选列表删除该路径无效，必须在登记环节阻止"） */
	if (pp_info->host_quals == NIL &&
		!(pgstrom_device_penalty &&
		  pgstrom_resolve_device(PGSTROM_OP_SCAN, baserel->relids, root,
								 baserel->rows, baserel->reltarget->width)
		  == PGSTROM_FORCE_CPU))
		pgstrom_remember_custom_path(root, baserel, cpath, parallel_nworkers > 0);"""

JOIN_OLD = """		/* remember the GPU-Join path */
		pgstrom_remember_custom_path(root, join_rel, cpath, be_parallel);"""
JOIN_NEW = """		/* remember the GPU-Join path */
		/* GGQO_PENALTY_REG：目标 CPU 时阻止登记（§2.5） */
		if (!(pgstrom_device_penalty &&
			  pgstrom_resolve_device(PGSTROM_OP_JOIN, join_rel->relids, root,
									 join_rel->rows, join_rel->reltarget->width)
			  == PGSTROM_FORCE_CPU))
			pgstrom_remember_custom_path(root, join_rel, cpath, be_parallel);"""


def patch(path: Path, old: str, new: str, tag: str) -> None:
    t = path.read_text(encoding="utf-8")
    if new in t:
        print(f"  {path.name}: 已打过")
        return
    assert old in t, f"{path.name}: 锚点未找到（{tag}）"
    path.write_text(t.replace(old, new, 1), encoding="utf-8")
    print(f"  {path.name}: {tag}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/xsy/GGQO/pg-strom-master")
    args = ap.parse_args()
    d = Path(args.src) / "src"
    patch(d / "gpu_scan.c", SCAN_OLD, SCAN_NEW, "扫描：目标 CPU 时不登记")
    patch(d / "gpu_join.c", JOIN_OLD, JOIN_NEW, "连接：目标 CPU 时不登记")
    print("  下一步 make && make install && restart_db.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
