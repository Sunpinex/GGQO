#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 9：Pinned 预取失败改为非致命。"""
from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path("/home/xsy/GGQO/pg-strom-master")
p = REPO / "src/gpu_service.c"
clean = subprocess.run(["git", "-C", str(REPO), "show", "HEAD:src/gpu_service.c"],
                       capture_output=True, text=True, check=True).stdout
text = clean

old_a = ("\t\t\trc = gpuMemoryPrefetchKDS((kern_data_store *)m_kds_src,\n"
         "\t\t\t\t\t\t\t\t\t  gcontext_curr->cuda_mlocation);\n"
         "\t\t\tif (rc != CUDA_SUCCESS)\n"
         "\t\t\t{\n"
         "\t\t\t\tgpuClientELog(gclient, \"failed on gpuMemoryPrefetchKDS: %s\",\n"
         "\t\t\t\t\t\t\t  cuStrError(rc));\n"
         "\t\t\t\tgoto error;\n"
         "\t\t\t}\n")
new_a = ("\t\t\trc = gpuMemoryPrefetchKDS((kern_data_store *)m_kds_src,\n"
         "\t\t\t\t\t\t\t\t\t  gcontext_curr->cuda_mlocation);\n"
         "\t\t\tif (rc != CUDA_SUCCESS)\n"
         "\t\t\t\t__gsInfo(\"GGQO_PIN_SKIP prefetch: %s\", cuStrError(rc));\n")

old_b = ("\t\trc = gpuMemoryPrefetchKDS((kern_data_store *)m_kds_src,\n"
         "\t\t\t\t\t\t\t\t  gcontext->cuda_mlocation);\n"
         "\t\tif (rc != CUDA_SUCCESS)\n"
         "\t\t{\n"
         "\t\t\tgpuClientELog(gclient, \"failed on gpuMemoryPrefetchKDS: %s\",\n"
         "\t\t\t\t\t\t  cuStrError(rc));\n"
         "\t\t\tgoto error;\n"
         "\t\t}\n")
new_b = ("\t\trc = gpuMemoryPrefetchKDS((kern_data_store *)m_kds_src,\n"
         "\t\t\t\t\t\t\t\t  gcontext->cuda_mlocation);\n"
         "\t\tif (rc != CUDA_SUCCESS)\n"
         "\t\t\t__gsInfo(\"GGQO_PIN_SKIP prefetch: %s\", cuStrError(rc));\n")

n = 0
for old, new in ((old_a, new_a), (old_b, new_b)):
    if old in text:
        text = text.replace(old, new, 1)
        n += 1
p.write_text(text, encoding="utf-8")
print("patched", n)
