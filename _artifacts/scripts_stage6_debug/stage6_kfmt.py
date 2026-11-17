#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：内核打印重建输入格式。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
CU = SRC / "src/cuda_gpujoin.cu"
text = CU.read_text(encoding="utf-8")
marker = "\tif (kds_src->format == KDS_FORMAT_ROW)"
if "GGQO_KFMT" not in text:
    ins = ('\tif (blockIdx.x == 0 && threadIdx.x == 0)\n'
           '\t\tprintf("GGQO_KFMT dst=%d(%c) src=%d(%c) nitems=%u\\n",\n'
           '\t\t\t   (int)kds_dst->format, (char)kds_dst->format,\n'
           '\t\t\t   (int)kds_src->format, (char)kds_src->format,\n'
           '\t\t\t   kds_src->nitems);\n')
    if text.count(marker) != 1:
        raise SystemExit("marker not unique")
    text = text.replace(marker, ins + marker, 1)
    CU.write_text(text, encoding="utf-8")
print("patched kernel format printf")
