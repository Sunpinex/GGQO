#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：第二处预取诊断。"""
from __future__ import annotations

from pathlib import Path

p = Path("/home/xsy/GGQO/pg-strom-master/src/gpu_service.c")
text = p.read_text(encoding="utf-8")
anchor = ("\t\t/* prefetch the source buffer */\n"
          "\t\trc = gpuMemoryPrefetchKDS((kern_data_store *)m_kds_src,")
log = ("\t\tgpuClientELog(gclient, \"GGQO_PINLEN len=%lu alloc=%lu fmt=%d dev=%d\",\n"
       "\t\t\t\t\t  ((kern_data_store *)m_kds_src)->length,\n"
       "\t\t\t\t\t  gq_src->gpumem_lengths[i],\n"
       "\t\t\t\t\t  (int)((kern_data_store *)m_kds_src)->format,\n"
       "\t\t\t\t\t  gcontext->cuda_mlocation.id);\n")
if "GGQO_PINLEN" in text:
    print("already")
elif anchor in text:
    text = text.replace(anchor, anchor.split("\n")[0] + "\n" + log + anchor.split("\n")[1], 1)
    p.write_text(text, encoding="utf-8")
    print("patched second")
else:
    print("anchor not found")
