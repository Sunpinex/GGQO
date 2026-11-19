#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：Pinned 预取长度诊断日志。"""
from __future__ import annotations

from pathlib import Path

p = Path("/home/xsy/GGQO/pg-strom-master/src/gpu_service.c")
text = p.read_text(encoding="utf-8")

if "GGQO_PIN_MISMATCH" not in text:
    needle = "gpuMemoryPrefetchKDS((kern_data_store *)m_kds_src,"
    idx = 0
    count = 0
    while True:
        idx = text.find(needle, idx)
        if idx < 0:
            break
        # 定位语句起点所在行的缩进
        line_start = text.rfind("\n", 0, idx) + 1
        indent = text[line_start:idx]
        log = (f'\t\tif (((kern_data_store *)m_kds_src)->length >\n'
               f'\t\t\tgq_src->gpumem_lengths[i])\n'
               f'\t\t\tgpuClientELog(gclient,\n'
               f'\t\t\t\t\t\t  "GGQO_PIN_MISMATCH len=%lu alloc=%lu fmt=%d",\n'
               f'\t\t\t\t\t\t  ((kern_data_store *)m_kds_src)->length,\n'
               f'\t\t\t\t\t\t  gq_src->gpumem_lengths[i],\n'
               f'\t\t\t\t\t\t  (int)((kern_data_store *)m_kds_src)->format);\n')
        text = text[:line_start] + log + text[line_start:]
        idx = idx + len(log) + len(needle)
        count += 1
    p.write_text(text, encoding="utf-8")
    print("logged", count)
else:
    print("already logged")
