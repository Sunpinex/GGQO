#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：从 CXXFLAGS 过滤 C++ 不支持的选项。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
MK = SRC / "src/Makefile"
text = MK.read_text(encoding="utf-8")
if "GGQO_FILTER_CXX" not in text:
    anchor = "include ../Makefile.common\n"
    if anchor not in text:
        raise SystemExit("include anchor not found")
    text = text.replace(
        anchor,
        anchor + "\n# GGQO_FILTER_CXX\n"
        "CXXFLAGS := $(filter-out -fexcess-precision=standard,$(CXXFLAGS))\n",
        1)
    MK.write_text(text, encoding="utf-8")
print("patched CXXFLAGS filter")
