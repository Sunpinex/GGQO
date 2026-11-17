#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：为 HOST_NUMA_ID 的使用加版本保护。"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
SVC = SRC / "src/gpu_service.c"
text = SVC.read_text(encoding="utf-8")
pattern = re.compile(r"[ \t]*gcontext->host_numa_id[ \t]*=[ \t]*dattrs->HOST_NUMA_ID;[ \t]*\n")
m = pattern.search(text)
if not m:
    raise SystemExit("host_numa_id assignment not found")
repl = (
    "#if CUDA_VERSION >= 12080\n"
    "        gcontext->host_numa_id = dattrs->HOST_NUMA_ID;\n"
    "#else\n"
    "        gcontext->host_numa_id = -1;\n"
    "#endif\n"
)
text = text[:m.start()] + repl + text[m.end():]
SVC.write_text(text, encoding="utf-8")
print("patched host_numa_id guard")
