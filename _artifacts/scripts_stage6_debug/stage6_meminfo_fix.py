#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：显存函数改用驱动 API。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
MISC = SRC / "src/misc.c"
COMPAT = SRC / "src/pg_compat.h"

misc = MISC.read_text(encoding="utf-8")
misc = misc.replace('#include "pg_strom.h"\n#include <cuda_runtime.h>', '#include "pg_strom.h"', 1)
marker = "\n/*\n * pgstrom_gpu_mem_info"
if marker in misc:
    misc = misc[:misc.index(marker)]
misc += '''

/*
 * pgstrom_gpu_mem_info - 返回 "free,total"（字节），驱动 API 版本
 */
PG_FUNCTION_INFO_V1(pgstrom_gpu_mem_info);
Datum
pgstrom_gpu_mem_info(PG_FUNCTION_ARGS)
{
\tCUdevice\tdev;
\tCUcontext\tctx = NULL;
\tsize_t\t\tfree_bytes = 0;
\tsize_t\t\ttotal_bytes = 0;
\tCUresult\trc;
\tchar\t\tbuf[128];

\trc = cuInit(0);
\tif (rc == CUDA_SUCCESS)
\t\trc = cuDeviceGet(&dev, 0);
\tif (rc == CUDA_SUCCESS)
\t\trc = cuCtxCreate(&ctx, 0, dev);
\tif (rc == CUDA_SUCCESS)
\t\trc = cuMemGetInfo(&free_bytes, &total_bytes);
\tif (ctx)
\t\tcuCtxDestroy(ctx);
\tif (rc != CUDA_SUCCESS)
\t\tereport(ERROR,
\t\t\t\t(errmsg("cuMemGetInfo failed: %d", (int)rc)));
\tsnprintf(buf, sizeof(buf), "%zu,%zu", free_bytes, total_bytes);
\tPG_RETURN_TEXT_P(cstring_to_text(buf));
}
'''
MISC.write_text(misc, encoding="utf-8")

compat = COMPAT.read_text(encoding="utf-8")
compat = compat.replace("CUmemAdvise advice", "CUmem_advise advice")
COMPAT.write_text(compat, encoding="utf-8")
print("patched driver-api mem info")
