#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：重建目标头显式继承格式。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
SVC = SRC / "src/gpu_service.c"
text = SVC.read_text(encoding="utf-8")
anchor = "\tmemcpy(kds_head, kds_src, KDS_HEAD_LENGTH(kds_src));\n"
if "kds_head->format = kds_src->format;" not in text:
    if text.count(anchor) != 1:
        raise SystemExit(f"anchor count={text.count(anchor)}")
    text = text.replace(anchor, anchor + "\tkds_head->format = kds_src->format;\n", 1)
    SVC.write_text(text, encoding="utf-8")
print("patched kds_head format")
