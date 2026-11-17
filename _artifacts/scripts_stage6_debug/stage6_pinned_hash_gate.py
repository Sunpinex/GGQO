#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：Pinned 重建路径加 HASH 格式门控，并记录格式。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
SVC = SRC / "src/gpu_service.c"
text = SVC.read_text(encoding="utf-8")

old_cond = "else if (kds_nchunks > 1)"
new_cond = "else if (kds_nchunks > 1 && kds_src->format == KDS_FORMAT_HASH)"
if old_cond not in text:
    raise SystemExit("condition anchor not found")
text = text.replace(old_cond, new_cond, 1)

old_log = '"GGQO_PINNED depth=%d nitems=%llu usage=%llu bytes=%zu partitions=%d"'
new_log = '"GGQO_PINNED depth=%d fmt=%d nitems=%llu usage=%llu bytes=%zu partitions=%d"'
if old_log not in text:
    raise SystemExit("log anchor not found")
text = text.replace(old_log, new_log, 1)
old_args = "depth, (unsigned long long)kds_nitems,"
new_args = "depth, (int)kds_src->format, (unsigned long long)kds_nitems,"
if old_args not in text:
    raise SystemExit("arg anchor not found")
text = text.replace(old_args, new_args, 1)

SVC.write_text(text, encoding="utf-8")
print("patched pinned hash gate")
