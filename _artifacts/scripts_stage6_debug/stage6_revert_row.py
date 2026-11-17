#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""恢复 cuda_gpujoin.cu 原始内容（移除行格式分支）。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
CU = SRC / "src/cuda_gpujoin.cu"
text = CU.read_text(encoding="utf-8")
start = "\tif (kds_src->format == KDS_FORMAT_ROW)"
if start in text:
    i = text.index(start)
    j = text.index("\t\treturn;\n\t}\n", i) + len("\t\treturn;\n\t}\n")
    text = text[:i] + text[j:]
    CU.write_text(text, encoding="utf-8")
    print("removed row branch")
else:
    print("row branch not present")
