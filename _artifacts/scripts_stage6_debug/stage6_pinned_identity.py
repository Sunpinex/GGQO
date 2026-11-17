#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：Pinned 日志加入会话与源缓冲标识。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
SVC = SRC / "src/gpu_service.c"
text = SVC.read_text(encoding="utf-8")
old_fmt = '"GGQO_PINNED depth=%d fmt=%d nitems=%llu usage=%llu bytes=%zu partitions=%d"'
new_fmt = ('"GGQO_PINNED depth=%d fmt=%d nitems=%llu usage=%llu bytes=%zu '
           'partitions=%d client=%p src=%p nsrc=%d"')
if old_fmt in text:
    text = text.replace(old_fmt, new_fmt, 1)
    old_args = ("depth, (int)kds_src->format, (unsigned long long)kds_nitems,\n"
                "\t\t\t\t   (unsigned long long)kds_usage, kds_head->length,\n"
                "\t\t\t\t   kbuf_parts ? kbuf_parts->hash_divisor : 0);")
    new_args = ("depth, (int)kds_src->format, (unsigned long long)kds_nitems,\n"
                "\t\t\t\t   (unsigned long long)kds_usage, kds_head->length,\n"
                "\t\t\t\t   kbuf_parts ? kbuf_parts->hash_divisor : 0,\n"
                "\t\t\t\t   (void *)gclient, (void *)gq_src, gq_src->gpumem_nitems);")
    if old_args not in text:
        raise SystemExit("args anchor not found")
    text = text.replace(old_args, new_args, 1)
    SVC.write_text(text, encoding="utf-8")
print("patched pinned identity log")
