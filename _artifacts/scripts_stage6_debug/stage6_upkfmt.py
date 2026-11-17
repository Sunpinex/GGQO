#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""上游：内核打印重建输入输出格式。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-upstream")
CU = SRC / "src/cuda_gpujoin.cu"
text = CU.read_text(encoding="utf-8")
if "GGQO_KFMT" not in text:
    lines = text.splitlines(keepends=True)
    idx = None
    for i, line in enumerate(lines):
        if "KDS_GET_ROWINDEX(kds_src)" in line:
            idx = i
            break
    if idx is None:
        raise SystemExit("rowindex anchor not found")
    ins = (
        '\tif (blockIdx.x == 0 && threadIdx.x == 0)\n'
        '\t\tprintf("GGQO_KFMT dst=%d(%c) src=%d(%c) nitems=%u\\n",\n'
        '\t\t\t   (int)kds_dst->format, (char)kds_dst->format,\n'
        '\t\t\t   (int)kds_src->format, (char)kds_src->format,\n'
        '\t\t\t   kds_src->nitems);\n'
    )
    lines.insert(idx + 1, ins)
    CU.write_text("".join(lines), encoding="utf-8")
print("patched upstream kernel printf")
