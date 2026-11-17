#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：显存函数改放到 misc.c，并链接 cudart。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
DEV = SRC / "src/gpu_device.c"
MISC = SRC / "src/misc.c"
MK = SRC / "src/Makefile"

# 1) 撤销 gpu_device.c 末尾的追加
text = DEV.read_text(encoding="utf-8")
marker = "\n/*\n * pgstrom_gpu_mem_info"
if marker in text:
    text = text[:text.index(marker)] + "\n"
    DEV.write_text(text, encoding="utf-8")

# 2) misc.c 追加函数
misc = MISC.read_text(encoding="utf-8")
if "cuda_runtime.h" not in misc:
    misc = misc.replace('#include "pg_strom.h"', '#include "pg_strom.h"\n#include <cuda_runtime.h>', 1)
if "pgstrom_gpu_mem_info" not in misc:
    misc += '''

/*
 * pgstrom_gpu_mem_info - 返回 "free,total"（字节）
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
    MISC.write_text(misc, encoding="utf-8")

# 3) 链接 cudart
mk = MK.read_text(encoding="utf-8")
if "-lcudart" not in mk:
    if "SHLIB_LINK" in mk:
        lines = []
        for line in mk.splitlines():
            if line.startswith("SHLIB_LINK") and not line.rstrip().endswith("\\"):
                line = line.rstrip() + " -lcudart"
            lines.append(line)
        mk = "\n".join(lines) + "\n"
    else:
        mk += "\nSHLIB_LINK += -lcudart\n"
    MK.write_text(mk, encoding="utf-8")
print("patched misc.c mem info and cudart link")
