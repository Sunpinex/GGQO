#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：重建目标固定为 HASH 格式与哈希槽。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
SVC = SRC / "src/gpu_service.c"
text = SVC.read_text(encoding="utf-8")
text = text.replace("\tkds_head->format = kds_src->format;\n",
                    "\tkds_head->format = KDS_FORMAT_HASH;\n", 1)
old = ("\tkds_nslots = (kds_src->format == KDS_FORMAT_HASH)\n"
       "\t\t? KDS_GET_HASHSLOT_WIDTH(kds_nitems) : 0;\n")
new = "\tkds_nslots = KDS_GET_HASHSLOT_WIDTH(kds_nitems);\n"
if old in text:
    text = text.replace(old, new, 1)
SVC.write_text(text, encoding="utf-8")
print("patched kds_head hash format")
