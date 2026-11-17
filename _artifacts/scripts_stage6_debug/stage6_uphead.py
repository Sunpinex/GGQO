#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""上游：记录构造出的目标头。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-upstream")
SVC = SRC / "src/gpu_service.c"
text = SVC.read_text(encoding="utf-8")
anchor = "\tkds_head->hash_nslots = kds_nslots;\n"
if "GGQO_HEAD" not in text:
    ins = anchor + ('\telog(LOG, "GGQO_HEAD depth=%d fmt=%c nitems=%llu nslots=%llu "\n'
                    '\t\t "chunks=%d srchdr=%zu len=%zu",\n'
                    '\t\t depth, (char)kds_head->format,\n'
                    '\t\t (unsigned long long)kds_nitems,\n'
                    '\t\t (unsigned long long)kds_nslots, kds_nchunks,\n'
                    '\t\t src_hdr_sz, (size_t)kds_head->length);\n')
    text = text.replace(anchor, ins, 1)
    SVC.write_text(text, encoding="utf-8")
print("patched head log")
