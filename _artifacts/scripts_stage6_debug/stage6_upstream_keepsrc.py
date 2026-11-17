#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""上游实验：重建后不释放源缓冲，验证跨会话提前释放假设。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-upstream")
SVC = SRC / "src/gpu_service.c"
text = SVC.read_text(encoding="utf-8")
old = """\t\t/* release m_kds_src */
\t\trc = cuMemFree(m_kds_src);
\t\tif (rc != CUDA_SUCCESS)
\t\t{
\t\t\tgpuClientELog(gclient, "failed on cuMemFree: %s",
\t\t\t\t\t\t  cuStrError(rc));
\t\t\tgoto error;
\t\t}
\t\tgq_src->gpumem_devptrs[i] = 0UL;
"""
new = """\t\t/* GGQO: keep source buffers for the other sessions */
"""
if old not in text:
    raise SystemExit("free block not found")
text = text.replace(old, new, 1)
SVC.write_text(text, encoding="utf-8")
print("patched keep source buffers")
