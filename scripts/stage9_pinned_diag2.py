#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：定向 Pinned 预取诊断。"""
from __future__ import annotations

from pathlib import Path

p = Path("/home/xsy/GGQO/pg-strom-master/src/gpu_service.c")
text = p.read_text(encoding="utf-8")

anchors = [
    "\t\t\trc = gpuMemoryPrefetchKDS((kern_data_store *)m_kds_src,\n"
    "\t\t\t\t\t\t\t\t\t  gcontext_curr->cuda_mlocation);",
    "\t\t/* prefetch the source buffer */\n"
    "\t\trc = gpuMemoryPrefetchKDS((kern_data_store *)m_kds_src,\n"
    "\t\t\t\t\t\t\t\t  gcontext->cuda_mlocation);",
]
log = ('\t\tgpuClientELog(gclient, "GGQO_PIN len=%lu alloc=%lu fmt=%d",\n'
       '\t\t\t\t\t  ((kern_data_store *)m_kds_src)->length,\n'
       '\t\t\t\t\t  gq_src->gpumem_lengths[i],\n'
       '\t\t\t\t\t  (int)((kern_data_store *)m_kds_src)->format);\n')
count = 0
for a in anchors:
    if "GGQO_PIN len=" in text:
        break
    if a in text:
        text = text.replace(a, log + a, 1)
        count += 1
p.write_text(text, encoding="utf-8")
print("patched", count)
