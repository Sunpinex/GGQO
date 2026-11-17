#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：把 Pinned 日志改为 LOG 级别。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
SVC = SRC / "src/gpu_service.c"
text = SVC.read_text(encoding="utf-8")
old = "gpuClientELog(gclient,\n\t\t\t\t   \"GGQO_PINNED"
new = "elog(LOG,\n\t\t\t\t \"GGQO_PINNED"
if old not in text:
    raise SystemExit("pinned log anchor not found")
text = text.replace(old, new, 1)
SVC.write_text(text, encoding="utf-8")
print("patched pinned log level")
