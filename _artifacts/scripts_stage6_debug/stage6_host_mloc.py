#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：预取位置改用 HOST 类型。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
SVC = SRC / "src/gpu_service.c"
text = SVC.read_text(encoding="utf-8")
old = ".type = CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT,"
new = ".type = CU_MEM_LOCATION_TYPE_HOST,"
if old in text:
    text = text.replace(old, new, 1)
    SVC.write_text(text, encoding="utf-8")
print("patched host mlocation type")
