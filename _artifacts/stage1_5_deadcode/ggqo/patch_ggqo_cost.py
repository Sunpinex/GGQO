#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§5.5/§5.7：把可微代价模型的**代价数值**注入 PG-Strom 的路径代价（第一切片：扫描）。

方案依据
--------
> §5.5：建立**单调换算** cost_units = u(latency)，保证与原生 GUC 代价同尺度；
>       模型不可用或校验失败时回退原生代价。
> §5.7：外置代价模型必须**同时写入内部各段与候选路径两段并保持一致**；
>       只改候选路径而不改内部段，会导致**子路径选择不一致**。

为什么现在做
------------
此前的注入是"设备指派"（告诉优化器哪条路径不要），模型算出的**代价数值**
从未进入优化器。本补丁让 GPU 扫描路径的代价按模型计算。

实现（第一切片：只做 gpu_scan.c）
--------------------------------
在 `__gpuScanBuildPlanInfo()` 里，`pp_info->startup_cost/run_cost` 赋值处覆盖：

    t_cpu = rows/T_cpu + bytes/BW_cpu
    t_gpu = rows/(T_gpu·eff) + bytes/BW_gpu + bytes/BW_pcie
    ratio = t_gpu / t_cpu
    run_cost = (pages·seq_page_cost + rows·cpu_tuple_cost) · ratio

即：**GPU 路径的代价 = 同等工作量的 CPU 代价 × 模型算出的 GPU/CPU 时间比**。
比值 <1 → 优化器自然选 GPU；>1 → 自然选 CPU。这就是 §5.5 的"同尺度换算"。

因为改的是 `pp_info` 的内部段，候选路径（366 行附近）从它们派生，
上下游看到的是同一套数值——满足 §5.7。

GUC
---
    pg_strom.ggqo_cost          开关（默认 off，保持原生行为）
    pg_strom.ggqo_t_cpu         行/秒（默认取标定值 15.8e6）
    pg_strom.ggqo_t_gpu         23.4e6
    pg_strom.ggqo_bw_cpu        111e9 B/s
    pg_strom.ggqo_bw_gpu        919e9
    pg_strom.ggqo_bw_pcie       24.9e9
    pg_strom.ggqo_eff_scan      1.0
    pg_strom.ggqo_width_slope   0.0037
    pg_strom.ggqo_width_ref     24.0

用法：
    python src/ggqo/patch_ggqo_cost.py --src /home/xsy/GGQO/pg-strom-master
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARK = "GGQO_COST"

VAR_ANCHOR = """bool						pgstrom_device_penalty = false;"""
VAR_NEW = """bool						pgstrom_device_penalty = false;

/* GGQO_COST (§5.5/§5.7)：用可微代价模型的数值覆盖 GPU 路径代价 */
bool						pgstrom_ggqo_cost = false;
double						pgstrom_ggqo_t_cpu = 15.8e6;
double						pgstrom_ggqo_t_gpu = 23.4e6;
double						pgstrom_ggqo_bw_cpu = 111.0e9;
double						pgstrom_ggqo_bw_gpu = 919.0e9;
double						pgstrom_ggqo_bw_pcie = 24.9e9;
double						pgstrom_ggqo_eff_scan = 1.0;
double						pgstrom_ggqo_width_slope = 0.0037;
double						pgstrom_ggqo_width_ref = 24.0;"""

GUC_ANCHOR = """	DefineCustomBoolVariable("pg_strom.device_penalty","""
GUC_NEW = """	DefineCustomBoolVariable("pg_strom.ggqo_cost",
							 "GGQO_COST: use the differentiable cost model to price"
							 " GPU paths (proposal 5.5/5.7)",
							 NULL,
							 &pgstrom_ggqo_cost,
							 false,
							 PGC_USERSET,
							 GUC_NOT_IN_SAMPLE,
							 NULL, NULL, NULL);
	DefineCustomRealVariable("pg_strom.ggqo_t_cpu",
							 "GGQO_COST: CPU rows/sec",
							 NULL, &pgstrom_ggqo_t_cpu,
							 15.8e6, 1.0, 1e12, PGC_USERSET, 0, NULL, NULL, NULL);
	DefineCustomRealVariable("pg_strom.ggqo_t_gpu",
							 "GGQO_COST: GPU rows/sec",
							 NULL, &pgstrom_ggqo_t_gpu,
							 23.4e6, 1.0, 1e12, PGC_USERSET, 0, NULL, NULL, NULL);
	DefineCustomRealVariable("pg_strom.ggqo_bw_cpu",
							 "GGQO_COST: CPU bytes/sec",
							 NULL, &pgstrom_ggqo_bw_cpu,
							 111.0e9, 1.0, 1e15, PGC_USERSET, 0, NULL, NULL, NULL);
	DefineCustomRealVariable("pg_strom.ggqo_bw_gpu",
							 "GGQO_COST: GPU bytes/sec",
							 NULL, &pgstrom_ggqo_bw_gpu,
							 919.0e9, 1.0, 1e15, PGC_USERSET, 0, NULL, NULL, NULL);
	DefineCustomRealVariable("pg_strom.ggqo_bw_pcie",
							 "GGQO_COST: PCIe bytes/sec",
							 NULL, &pgstrom_ggqo_bw_pcie,
							 24.9e9, 1.0, 1e15, PGC_USERSET, 0, NULL, NULL, NULL);
	DefineCustomRealVariable("pg_strom.ggqo_eff_scan",
							 "GGQO_COST: GPU scan efficiency",
							 NULL, &pgstrom_ggqo_eff_scan,
							 1.0, 0.01, 1.0, PGC_USERSET, 0, NULL, NULL, NULL);
	DefineCustomRealVariable("pg_strom.ggqo_width_slope",
							 "GGQO_COST: width penalty slope",
							 NULL, &pgstrom_ggqo_width_slope,
							 0.0037, 0.0, 1.0, PGC_USERSET, 0, NULL, NULL, NULL);
	DefineCustomRealVariable("pg_strom.ggqo_width_ref",
							 "GGQO_COST: reference width (bytes)",
							 NULL, &pgstrom_ggqo_width_ref,
							 24.0, 1.0, 4096.0, PGC_USERSET, 0, NULL, NULL, NULL);

	DefineCustomBoolVariable("pg_strom.device_penalty","""

HDR_ANCHOR = """extern double pgstrom_device_penalty_cost(int optype, Bitmapset *relids,
										  PlannerInfo *root,
										  double rows, int width);"""
HDR_NEW = """extern double pgstrom_device_penalty_cost(int optype, Bitmapset *relids,
										  PlannerInfo *root,
										  double rows, int width);

/* GGQO_COST */
extern bool		pgstrom_ggqo_cost;
extern double	pgstrom_ggqo_t_cpu;
extern double	pgstrom_ggqo_t_gpu;
extern double	pgstrom_ggqo_bw_cpu;
extern double	pgstrom_ggqo_bw_gpu;
extern double	pgstrom_ggqo_bw_pcie;
extern double	pgstrom_ggqo_eff_scan;
extern double	pgstrom_ggqo_width_slope;
extern double	pgstrom_ggqo_width_ref;"""

SCAN_ANCHOR = """	pp_info->startup_cost = startup_cost;
	pp_info->run_cost = run_cost;"""
SCAN_NEW = """	/*
	 * GGQO_COST（§5.5/§5.7）：用可微代价模型的数值覆盖本扫描的代价。
	 *
	 * 换算方式（§5.5 的"同尺度"）：GPU 路径代价
	 *   = 同等工作量的 CPU 代价 × 模型算出的 (t_gpu / t_cpu)
	 * 于是比值 <1 时优化器自然选 GPU，>1 时自然选 CPU——
	 * 不需要"强制"，也不需要事后改路径代价。
	 *
	 * 注意：改的是 pp_info 的**内部各段**，候选路径从它们派生（§5.7 要求
	 * "内部各段与候选路径两段保持一致"；只改后者会导致子路径选择不一致）。
	 */
	if (pgstrom_ggqo_cost)
	{
		double	__rows = Max(1.0, total_ntuples);
		double	__width = (double) baserel->reltarget->width;
		double	__bytes;
		double	__wf;
		double	__eff;
		double	__t_cpu;
		double	__t_gpu;
		double	__ratio;
		Cost	__c_cpu;

		if (__width < 8.0)
			__width = 8.0;
		__bytes = __rows * __width;
		__wf = 1.0 + pgstrom_ggqo_width_slope *
					  Max(0.0, __width - pgstrom_ggqo_width_ref);
		__eff = pgstrom_ggqo_eff_scan / __wf;
		__t_cpu = __rows / pgstrom_ggqo_t_cpu + __bytes / pgstrom_ggqo_bw_cpu;
		__t_gpu = __rows / (pgstrom_ggqo_t_gpu * __eff)
				  + __bytes / pgstrom_ggqo_bw_gpu
				  + __bytes / pgstrom_ggqo_bw_pcie;
		__ratio = (__t_cpu > 0.0 ? __t_gpu / __t_cpu : 1.0);
		__c_cpu = total_npages * seq_page_cost + __rows * cpu_tuple_cost;
		startup_cost = 0.0;
		run_cost = __c_cpu * __ratio;
		final_cost = 0.0;
	}

	pp_info->startup_cost = startup_cost;
	pp_info->run_cost = run_cost;"""


def patch(path: Path, old: str, new: str, tag: str) -> None:
    t = path.read_text(encoding="utf-8")
    if new in t:
        print(f"  {path.name}: 已打过（{tag}）")
        return
    assert old in t, f"{path.name}: 锚点未找到（{tag}）"
    path.write_text(t.replace(old, new, 1), encoding="utf-8")
    print(f"  {path.name}: {tag}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/xsy/GGQO/pg-strom-master")
    args = ap.parse_args()
    d = Path(args.src) / "src"

    m = d / "main.c"
    if MARK in m.read_text(encoding="utf-8"):
        print("  已打过主补丁")
    else:
        patch(m, VAR_ANCHOR, VAR_NEW, "GUC 变量")
        patch(m, GUC_ANCHOR, GUC_NEW, "GUC 注册")
    patch(d / "pg_strom.h", HDR_ANCHOR, HDR_NEW, "头文件声明")
    patch(d / "gpu_scan.c", SCAN_ANCHOR, SCAN_NEW, "扫描代价注入")
    print("  下一步 make && make install && restart_db.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
