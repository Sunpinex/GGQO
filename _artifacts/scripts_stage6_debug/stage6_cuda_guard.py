#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：为 CUDA 12.1 缺失的设备属性加版本保护。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
HDR = SRC / "src/gpu_devattrs.h"
text = HDR.read_text(encoding="utf-8")
if "#if CUDA_VERSION >= 12080" not in text:
    start = "DEV_ATTR(HANDLE_TYPE_FABRIC_SUPPORTED"
    end = 'DEV_ATTR(HOST_NUMA_MULTINODE_IPC_SUPPORTED, "Device supports HOST_NUMA location IPC between nodes in a multi-node system.")'
    if text.count(start) != 1 or text.count(end) != 1:
        raise SystemExit("anchor not unique")
    text = text.replace(start, "#if CUDA_VERSION >= 12080\n" + start, 1)
    text = text.replace(end, end + "\n#endif", 1)
    HDR.write_text(text, encoding="utf-8")
print("patched cuda attribute guards")
