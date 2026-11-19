#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把服务器仓库按阶段整理：调试脚本与历史文档移入归档。"""
from __future__ import annotations

import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ARCH = REPO / "_artifacts"
DOCS_ARCH = REPO / "docs/_archive"

CORE6 = {
    "stage6_microbench.py", "stage6_transfer.py", "stage6_parallel.py",
    "stage6_parallel_fit.py", "stage6_memory.py", "stage6_peak_memory.py",
    "stage6_peak_sampled.py", "stage6_concurrency.py", "stage6_solver.py",
    "stage6_residual.py", "stage6_holdout.py", "stage6_scaling.py",
    "stage6_cache.py", "stage6_bandwidth.cu", "stage6_bandwidth_run.sh",
    "stage6_pinned_verify.py", "stage6_pinned_onegpu_verify.py",
    "stage6_make_build_big2.sh", "stage6_make_pindim.sh", "stage6_mp_compare.sh",
    "stage6_calib.sh", "stage6_threshold_scan2.sh", "stage6_threshold_scan3.sh",
    "stage6_licensed_run.sh", "stage6_partition_cap.sh",
}
MOVE5 = {
    "stage5_audit3.py", "stage5_cache_trace.py", "stage5_cache_trace_build.sh",
    "stage5_cost_adapter.py", "stage5_cost_build.sh", "stage5_cost_check.py",
    "stage5_cost_check_build.sh", "stage5_cost_fix_build.sh",
    "stage5_cost_fix_segments.py", "stage5_cost_join.py",
    "stage5_cost_join_build.sh", "stage5_cost_preagg.py",
    "stage5_cost_preagg_build.sh", "stage5_partition.sh",
    "stage5_partition2.sh", "stage5_partition3.sh", "stage5_pinned_probe.py",
    "stage5_slow_digest.py",
}
MOVE4 = {
    "stage4_complete.py", "stage4_joinorder_all.py", "stage4_joinorder_build.sh",
    "stage4_joinorder_more.py", "stage4_joinorder_more2.py",
    "stage4_joinorder_patch.py", "stage4_joinorder_test.py",
}
MOVE3 = {"stage3_build.sh", "stage3_pinned_test.py"}
DOCS = {
    "阶段6_Pinned缺陷.md", "阶段6_峰值显存与Pinned.md",
    "阶段6_Pinned修复进展.md", "阶段1-5_文件清单.md",
}


def move(src: Path, dst_dir: Path) -> bool:
    if not src.exists():
        return False
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst_dir / src.name))
    return True


counts = {}
for name, dst in (("stage6", ARCH / "scripts_stage6_debug"),
                  ("stage5", ARCH / "scripts_stage5_debug"),
                  ("stage4", ARCH / "scripts_stage4_debug"),
                  ("stage3", ARCH / "scripts_stage3_debug")):
    counts[name] = 0
for p in sorted((REPO / "scripts").glob("stage6_*")):
    if p.name not in CORE6 and move(p, ARCH / "scripts_stage6_debug"):
        counts["stage6"] += 1
for p in sorted((REPO / "scripts").glob("stage5_*")):
    if p.name in MOVE5 and move(p, ARCH / "scripts_stage5_debug"):
        counts["stage5"] += 1
for p in sorted((REPO / "scripts").glob("stage4_*")):
    if p.name in MOVE4 and move(p, ARCH / "scripts_stage4_debug"):
        counts["stage4"] += 1
for p in sorted((REPO / "scripts").glob("stage3_*")):
    if p.name in MOVE3 and move(p, ARCH / "scripts_stage3_debug"):
        counts["stage3"] += 1
for name in DOCS:
    move(REPO / "docs" / name, DOCS_ARCH)
print(counts)
