#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""上游修复：从设备拷回内层缓冲头，再构造重建目标。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-upstream")
SVC = SRC / "src/gpu_service.c"
text = SVC.read_text(encoding="utf-8")

helper = """
static bool
ggqo_copy_kds_prefix(CUdeviceptr devptr, kern_data_store *dst)
{
\tCUresult rc = cuMemcpyDtoH(dst, devptr,
\t\t\t\t\t\t   offsetof(kern_data_store, colmeta));
\treturn (rc == CUDA_SUCCESS);
}
"""

anchor_fn = "__setupGpuJoinPinnedInnerBufferCommon(gpuClient *gclient,"
if "ggqo_copy_kds_prefix" not in text:
    idx = text.index(anchor_fn)
    # 回退到函数定义前的空行
    fn_start = text.rfind("\n\n", 0, idx)
    text = text[:fn_start] + helper + text[fn_start:]

old_loop = """\tfor (int i=0; i < gq_src->gpumem_nitems; i++)
\t{
\t\tkern_data_store *__kds = (kern_data_store *)gq_src->gpumem_devptrs[i];

\t\tif (!__kds)
\t\t\tcontinue;
\t\tif (!kds_src)
\t\t\tkds_src = __kds;
\t\tkds_nchunks++;
\t\tkds_nitems += __kds->nitems;
\t\tkds_usage  += __kds->usage;
\t}
"""
new_loop = """\t{
\t\tkern_data_store *src_hdr = NULL;
\t\tsize_t\t\t\tsrc_hdr_sz = 0;

\t\tfor (int i=0; i < gq_src->gpumem_nitems; i++)
\t\t{
\t\t\tCUdeviceptr\t__dev = gq_src->gpumem_devptrs[i];
\t\t\tkern_data_store __prefix;

\t\t\tif (!__dev)
\t\t\t\tcontinue;
\t\t\tif (!ggqo_copy_kds_prefix(__dev, &__prefix))
\t\t\t{
\t\t\t\tgpuClientELog(gclient, "failed on cuMemcpyDtoH(kds header)");
\t\t\t\tpthreadRWLockUnlock(&gq_src->m_kds_rwlock);
\t\t\t\treturn false;
\t\t\t}
\t\t\tif (!kds_src)
\t\t\t{
\t\t\t\tkds_src = (kern_data_store *)__dev;
\t\t\t\tsrc_hdr_sz = MAXALIGN(offsetof(kern_data_store, colmeta) +
\t\t\t\t\t\t\t\t\t  sizeof(kern_colmeta) * __prefix.nr_colmeta);
\t\t\t\tsrc_hdr = palloc(src_hdr_sz);
\t\t\t\tif (cuMemcpyDtoH(src_hdr, __dev, src_hdr_sz) != CUDA_SUCCESS)
\t\t\t\t{
\t\t\t\t\tgpuClientELog(gclient, "failed on cuMemcpyDtoH(kds full header)");
\t\t\t\t\tpfree(src_hdr);
\t\t\t\t\tpthreadRWLockUnlock(&gq_src->m_kds_rwlock);
\t\t\t\t\treturn false;
\t\t\t\t}
\t\t\t}
\t\t\tkds_nchunks++;
\t\t\tkds_nitems += __prefix.nitems;
\t\t\tkds_usage  += __prefix.usage;
\t\t}
\t\tif (!src_hdr)
\t\t{
\t\t\tgpuClientELog(gclient, "No pinned inner buffer[%d] was found", depth);
\t\t\tpthreadRWLockUnlock(&gq_src->m_kds_rwlock);
\t\t\treturn false;
\t\t}
\t\tkds_head = alloca(src_hdr_sz);
\t\tmemcpy(kds_head, src_hdr, src_hdr_sz);
\t\tpfree(src_hdr);
\t}
"""
if old_loop not in text:
    raise SystemExit("loop anchor not found")
text = text.replace(old_loop, new_loop, 1)

old_head = """\tkds_head = alloca(KDS_HEAD_LENGTH(kds_src));
\tmemcpy(kds_head, kds_src, KDS_HEAD_LENGTH(kds_src));
"""
if old_head in text:
    text = text.replace(old_head, "", 1)

SVC.write_text(text, encoding="utf-8")
print("patched upstream header copy")
