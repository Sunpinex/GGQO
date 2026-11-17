#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：显存查询函数与 Pinned 日志插桩。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
DEV = SRC / "src/gpu_device.c"
SVC = SRC / "src/gpu_service.c"

text = DEV.read_text(encoding="utf-8")
if "pgstrom_gpu_mem_info" not in text:
    text += '''

/*
 * pgstrom_gpu_mem_info - 返回 "free,total"（字节），用于显存采样
 */
PG_FUNCTION_INFO_V1(pgstrom_gpu_mem_info);
Datum
pgstrom_gpu_mem_info(PG_FUNCTION_ARGS)
{
\tsize_t\t\tfree_bytes = 0;
\tsize_t\t\ttotal_bytes = 0;
\tcudaError_t rc = cudaMemGetInfo(&free_bytes, &total_bytes);
\tchar\t\tbuf[128];

\tif (rc != cudaSuccess)
\t\tereport(ERROR,
\t\t\t\t(errmsg("cudaMemGetInfo failed: %s", cudaGetErrorString(rc))));
\tsnprintf(buf, sizeof(buf), "%zu,%zu", free_bytes, total_bytes);
\tPG_RETURN_TEXT_P(cstring_to_text(buf));
}
'''
    DEV.write_text(text, encoding="utf-8")

svc = SVC.read_text(encoding="utf-8")
anchor = "\tkds_head->hash_nslots = kds_nslots;\n"
if svc.count(anchor) != 1:
    raise SystemExit(f"anchor count={svc.count(anchor)}")
if "GGQO_PINNED" not in svc:
    ins = anchor + (
        "\tgpuClientELog(gclient,\n"
        "\t\t\t\t   \"GGQO_PINNED depth=%d nitems=%llu usage=%llu bytes=%zu partitions=%d\",\n"
        "\t\t\t\t   depth, (unsigned long long)kds_nitems,\n"
        "\t\t\t\t   (unsigned long long)kds_usage, kds_head->length,\n"
        "\t\t\t\t   kbuf_parts ? kbuf_parts->hash_divisor : 0);\n"
    )
    svc = svc.replace(anchor, ins)
    SVC.write_text(svc, encoding="utf-8")
print("patched gpu mem info and pinned log")
