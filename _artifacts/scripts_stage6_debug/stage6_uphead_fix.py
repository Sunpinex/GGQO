#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""修正 GGQO_HEAD 日志的参数作用域。"""
from __future__ import annotations

import sys
from pathlib import Path

SVC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-upstream") / "src/gpu_service.c"
text = SVC.read_text(encoding="utf-8")
text = text.replace('"chunks=%d srchdr=%zu len=%zu",', '"chunks=%d len=%zu",')
text = text.replace("src_hdr_sz, (size_t)kds_head->length);", "(size_t)kds_head->length);")
SVC.write_text(text, encoding="utf-8")
print("fixed head log")
