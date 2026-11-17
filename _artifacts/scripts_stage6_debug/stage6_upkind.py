#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""上游：头部统计只接受投影缓冲。"""
from __future__ import annotations

import sys
from pathlib import Path

SVC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-upstream") / "src/gpu_service.c"
text = SVC.read_text(encoding="utf-8")
old = """\t\t\tif (!__dev)
\t\t\t\tcontinue;
\t\t\tif (!ggqo_copy_kds_prefix(__dev, &__prefix))"""
new = """\t\t\tif (!__dev)
\t\t\t\tcontinue;
\t\t\tif (gq_src->gpumem_kinds[i] != GQBUF_KIND__FINAL_PROJECTION_BUFFER)
\t\t\t\tcontinue;
\t\t\tif (!ggqo_copy_kds_prefix(__dev, &__prefix))"""
if old not in text:
    raise SystemExit("anchor not found")
text = text.replace(old, new, 1)
SVC.write_text(text, encoding="utf-8")
print("patched kind filter")
