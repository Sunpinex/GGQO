#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：读回重建目标头并记录。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
SVC = SRC / "src/gpu_service.c"
text = SVC.read_text(encoding="utf-8")
anchor = '\t__gsInfo("inner-buffer reconstruction (GPU%d, nitems=%u, nslots=%u, usage=%s, consumption=%s): %s",'
if "GGQO_RECON" not in text:
    if text.count(anchor) != 1:
        raise SystemExit(f"anchor count={text.count(anchor)}")
    ins = '''\t{
\t\tkern_data_store tmp_kds;
\t\tCUresult __rc = cuMemcpyDtoH(&tmp_kds, m_kds_in,
\t\t\t\t\t\t\t\t\t KDS_HEAD_LENGTH(kds_head));
\t\tif (__rc == CUDA_SUCCESS)
\t\t\telog(LOG, "GGQO_RECON dst nitems=%u usage=%llu nslots=%u fmt=%c",
\t\t\t\t  tmp_kds.nitems,
\t\t\t\t  (unsigned long long)tmp_kds.usage,
\t\t\t\t  tmp_kds.hash_nslots,
\t\t\t\t  (char)tmp_kds.format);
\t\telse
\t\t\telog(LOG, "GGQO_RECON readback failed: %d", (int)__rc);
\t}
'''
    text = text.replace(anchor, ins + anchor, 1)
    SVC.write_text(text, encoding="utf-8")
print("patched recon readback")
