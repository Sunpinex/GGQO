#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：Pinned 重建跳过源缓冲预取。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
SVC = SRC / "src/gpu_service.c"
text = SVC.read_text(encoding="utf-8")
old = """\t\t/* prefetch the source buffer */
\t\trc = gpuMemoryPrefetchKDS((kern_data_store *)m_kds_src,
\t\t\t\t\t\t\t\t  gcontext->cuda_mlocation);
\t\tif (rc != CUDA_SUCCESS)
\t\t{
\t\t\tgpuClientELog(gclient, "failed on gpuMemoryPrefetchKDS: %s",
\t\t\t\t\t\t  cuStrError(rc));
\t\t\tgoto error;
\t\t}
"""
new = """\t\t/* GGQO: pinned reconstruction does not prefetch the source */
\t\t(void) rc;
"""
if old not in text:
    raise SystemExit("prefetch block not found")
text = text.replace(old, new, 1)
SVC.write_text(text, encoding="utf-8")
print("patched skip prefetch")
