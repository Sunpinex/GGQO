#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：打印 GpuJoin 外层条件。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
J = SRC / "src/gpu_join.c"
text = J.read_text(encoding="utf-8")
anchor = "\t/* calls secondary module if exists */"
if text.count(anchor) != 1:
    raise SystemExit("anchor not unique")
ins = ("\telog(LOG, \"GGQO_GJ flags enabled=%d ready=%d join=%d\",\n"
       "\t\t (int)pgstrom_enabled(), (int)gpuserv_ready_accept(),\n"
       "\t\t (int)pgstrom_enable_gpujoin);\n" + anchor)
text = text.replace(anchor, ins, 1)
J.write_text(text, encoding="utf-8")
print("patched gj flags log")
