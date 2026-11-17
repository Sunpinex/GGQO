#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把上游验证过的 Pinned 修复移植到项目树，并撤销症状补丁。"""
from __future__ import annotations

import sys
from pathlib import Path

PROJ = Path("/home/xsy/GGQO/pg-strom-master")
UP = Path("/home/xsy/GGQO/pg-strom-upstream")
svc = (PROJ / "src/gpu_service.c").read_text(encoding="utf-8")

# 1. 去掉两处哈希槽清零
zero = """\t/* GGQO: initialize hash slots of the reconstruction destination */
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
if zero in svc:
    svc = svc.replace(zero, "", 2)

# 2. 去掉读回日志块
rb_start = "\t{\n\t\tkern_data_store tmp_kds;"
if rb_start in svc:
    i = svc.index(rb_start)
    j = svc.index("\t}\n", svc.index("GGQO_RECON readback failed", i)) + len("\t}\n")
    svc = svc[:i] + svc[j:]

# 3. 恢复预取调用
skip = """\t\t/* GGQO: pinned reconstruction does not prefetch the source */
\t\t(void) rc;
"""
prefetch = """\t\t/* prefetch the source buffer */
\t\trc = gpuMemoryPrefetchKDS((kern_data_store *)m_kds_src,
\t\t\t\t\t\t\t\t  gcontext->cuda_mlocation);
\t\tif (rc != CUDA_SUCCESS)
\t\t{
\t\t\tgpuClientELog(gclient, "failed on gpuMemoryPrefetchKDS: %s",
\t\t\t\t\t\t  cuStrError(rc));
\t\t\tgoto error;
\t\t}
"""
if skip in svc:
    svc = svc.replace(skip, prefetch, 1)

# 4. 去掉强制格式行
svc = svc.replace("\tkds_head->format = KDS_FORMAT_HASH;\n", "", 1)

# 5. 头部统计改为设备到头拷贝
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
\t\t\tif (gq_src->gpumem_kinds[i] != GQBUF_KIND__FINAL_PROJECTION_BUFFER)
\t\t\t\tcontinue;
\t\t\tif (cuMemcpyDtoH(&__prefix, __dev,
\t\t\t\t\t\t\t offsetof(kern_data_store, colmeta)) != CUDA_SUCCESS)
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
if old_loop not in svc:
    raise SystemExit("loop anchor not found")
svc = svc.replace(old_loop, new_loop, 1)

# 6. 去掉旧的 alloca/memcpy 构造
old_head = """\tkds_head = alloca(KDS_HEAD_LENGTH(kds_src));
\tmemcpy(kds_head, kds_src, KDS_HEAD_LENGTH(kds_src));
"""
if old_head in svc:
    svc = svc.replace(old_head, "", 1)

# 7. Pinned 日志去掉不可靠的格式字段
svc = svc.replace(
    '"GGQO_PINNED depth=%d fmt=%d nitems=%llu usage=%llu bytes=%zu partitions=%d client=%p src=%p nsrc=%d"',
    '"GGQO_PINNED depth=%d nitems=%llu usage=%llu bytes=%zu partitions=%d client=%p src=%p nsrc=%d"')
svc = svc.replace(
    "depth, (int)kds_src->format, (unsigned long long)kds_nitems,",
    "depth, (unsigned long long)kds_nitems,")

(PROJ / "src/gpu_service.c").write_text(svc, encoding="utf-8")

# 8. 内核恢复为上游版本并去掉调试打印
cu = (UP / "src/cuda_gpujoin.cu").read_text(encoding="utf-8")
start = cu.find('\tif (blockIdx.x == 0 && threadIdx.x == 0)\n\t\tprintf("GGQO_KFMT')
if start >= 0:
    end = cu.index("kds_src->nitems);\n", start) + len("kds_src->nitems);\n")
    cu = cu[:start] + cu[end:]
(PROJ / "src/cuda_gpujoin.cu").write_text(cu, encoding="utf-8")
print("ported pinned fix")
