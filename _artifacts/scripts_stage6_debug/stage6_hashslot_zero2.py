#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：重建前清零目标哈希槽（全部匹配处）。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
SVC = SRC / "src/gpu_service.c"
text = SVC.read_text(encoding="utf-8")
anchor = "\tmemcpy((void *)m_kds_in, kds_head, KDS_HEAD_LENGTH(kds_head));\n"
ins = anchor + """\t/* GGQO: initialize hash slots of the reconstruction destination */
\tif (kds_head->hash_nslots > 0)
\t{
\t\trc = cuMemsetD8(m_kds_in + KDS_HEAD_LENGTH(kds_head), 0,
\t\t\t\t\t\tsizeof(uint64_t) * kds_head->hash_nslots);
\t\tif (rc != CUDA_SUCCESS)
\t\t{
\t\t\tgpuClientELog(gclient, "failed on cuMemsetD8(hashslots): %s",
\t\t\t\t\t\t  cuStrError(rc));
\t\t\treturn false;
\t\t}
\t}
"""
if "GGQO: initialize hash slots" not in text:
    n = text.count(anchor)
    if n == 0:
        raise SystemExit("anchor not found")
    text = text.replace(anchor, ins)
    SVC.write_text(text, encoding="utf-8")
    print(f"patched {n} anchors")
