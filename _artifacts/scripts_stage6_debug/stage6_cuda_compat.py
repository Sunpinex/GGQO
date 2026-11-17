#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：为 CUDA 12.1 增加 _v2 兼容包装。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
HDR = SRC / "src/pg_compat.h"
text = HDR.read_text(encoding="utf-8")
marker = "\n/* GGQO_CUDA121_COMPAT"
if marker in text:
    text = text[:text.index(marker)]
text += '''

/* GGQO_CUDA121_COMPAT: CUDA 12.1 缺少 12.2+ 的 _v2 API 与 HOST_NUMA_CURRENT */
#ifndef CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT
#define CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT CU_MEM_LOCATION_TYPE_HOST
#endif
#if CUDA_VERSION < 12020
#undef cuMemPrefetchAsync
#undef cuMemAdvise
static inline CUresult
cuMemPrefetchAsync_v2(CUdeviceptr ptr, size_t sz, CUmemLocation loc,
                      unsigned int flags, CUstream stream)
{
    (void) flags;
    return (cuMemPrefetchAsync)(ptr, sz, loc.id, stream);
}
static inline CUresult
cuMemAdvise_v2(CUdeviceptr ptr, size_t sz, CUmemAdvise advice, CUmemLocation loc)
{
    return (cuMemAdvise)(ptr, sz, advice, loc.id);
}
#define cuMemPrefetchAsync(a,b,c,d,e)   cuMemPrefetchAsync_v2((a),(b),(c),(d),(e))
#define cuMemAdvise(a,b,c,d)            cuMemAdvise_v2((a),(b),(c),(d))
#endif
'''
HDR.write_text(text, encoding="utf-8")
print("patched cuda 12.1 compat")
