#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""缓存装入排查：在发送、接收、应用三处插日志（修正版）。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
GC = SRC / "src/gpu_cache.c"

text = GC.read_text(encoding="utf-8")


def patch(old, new):
    global text
    if text.count(old) != 1:
        raise SystemExit(f"anchor count={text.count(old)}: {old[:60]!r}")
    text = text.replace(old, new)


patch(
    "\t}\n\tpthreadMutexUnlock(mutex);\n}\n\nstatic void\ngpuCacheSendTxLog(",
    "\t}\n\tpthreadMutexUnlock(mutex);\n"
    "\t{\n"
    "\t\tstatic int __ggqo_send_traced = 0;\n\n"
    "\t\tif (__ggqo_send_traced < 10)\n"
    "\t\t{\n"
    "\t\t\telog(LOG, \"GGQO_CACHE send table=%s pindex=%d len=%zu\",\n"
    "\t\t\t\t get_rel_name(gc_desc->table_oid), pindex, len);\n"
    "\t\t\t__ggqo_send_traced++;\n"
    "\t\t}\n"
    "\t}\n"
    "}\n\nstatic void\ngpuCacheSendTxLog(",
)

patch(
    "\t\tnbytes = read(fdesc, pipe_buffer, pipe_bufsz);\n"
    "\t\tif (nbytes <= 0)",
    "\t\tnbytes = read(fdesc, pipe_buffer, pipe_bufsz);\n"
    "\t\tif (nbytes > 0)\n"
    "\t\t{\n"
    "\t\t\tstatic int __ggqo_recv_traced = 0;\n\n"
    "\t\t\tif (__ggqo_recv_traced < 10)\n"
    "\t\t\t{\n"
    "\t\t\t\t__GC_LOG(\"GGQO_CACHE recv nbytes=%zd\", nbytes);\n"
    "\t\t\t\t__ggqo_recv_traced++;\n"
    "\t\t\t}\n"
    "\t\t}\n"
    "\t\tif (nbytes <= 0)",
)

patch(
    "void *\ngpuCacheWorkerMain(void *__gcontext)",
    "static int __ggqo_apply_traced = 0;\n\n"
    "void *\ngpuCacheWorkerMain(void *__gcontext)",
)

patch(
    "\t\t\tgpuCacheProcessOneRedoLog(gcontext, log);\n"
    "\t\t\tread_off = sz;",
    "\t\t\tgpuCacheProcessOneRedoLog(gcontext, log);\n"
    "\t\t\tif (__ggqo_apply_traced < 20)\n"
    "\t\t\t{\n"
    "\t\t\t\t__GC_LOG(\"GGQO_CACHE apply len=%u\", log->length);\n"
    "\t\t\t\t__ggqo_apply_traced++;\n"
    "\t\t\t}\n"
    "\t\t\tread_off = sz;",
)

patch(
    "\t\t\tgpuCacheProcessOneRedoLog(gcontext, log);\n"
    "\t\t\tread_off += log->length;",
    "\t\t\tgpuCacheProcessOneRedoLog(gcontext, log);\n"
    "\t\t\tif (__ggqo_apply_traced < 20)\n"
    "\t\t\t{\n"
    "\t\t\t\t__GC_LOG(\"GGQO_CACHE apply len=%u\", log->length);\n"
    "\t\t\t\t__ggqo_apply_traced++;\n"
    "\t\t\t}\n"
    "\t\t\tread_off += log->length;",
)

patch(
    "\tkds_gc = (kern_gpucache_data_store *)m_kds_gc;\n",
    "\tkds_gc = (kern_gpucache_data_store *)m_kds_gc;\n"
    "\t__GC_LOG(\"GGQO_CACHE setup table=%u sig=%u required=%zu\",\n"
    "\t\t\t log->table_oid, log->table_sig, required);\n",
)

GC.write_text(text, encoding="utf-8")
print("patched cache trace")
