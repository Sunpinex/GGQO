#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：修正行格式重建内核的字段与偏移。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
CU = SRC / "src/cuda_gpujoin.cu"
text = CU.read_text(encoding="utf-8")

start = "\tif (kds_src->format == KDS_FORMAT_ROW)"
i = text.index(start)
j = text.index("\t\treturn;\n\t}\n", i) + len("\t\treturn;\n\t}\n")

new_block = '''\tif (kds_src->format == KDS_FORMAT_ROW)
\t{
\t\tfor (base = get_global_base();
\t\t\t base < kds_src->nitems;
\t\t\t base += get_global_size())
\t\t{
\t\t\tconst kern_tupitem *titem = NULL;
\t\t\tuint32_t\tindex = base + get_local_id();
\t\t\tuint32_t\ttupsz = 0;
\t\t\tuint32_t\trow_id;
\t\t\tuint32_t\tcount;
\t\t\tuint64_t\toffset;
\t\t\tuint64_t\ttotal_sz;

\t\t\tif (index < kds_src->nitems)
\t\t\t{
\t\t\t\ttitem = (const kern_tupitem *)
\t\t\t\t\t((const char *)kds_src + kds_src->length - rowindex[index]);
\t\t\t\ttupsz = MAXALIGN(titem->t_len);
\t\t\t}
\t\t\trow_id = pgstrom_stair_sum_binary(tupsz > 0, &count);
\t\t\toffset = pgstrom_stair_sum_uint64(tupsz, &total_sz);
\t\t\tif (get_local_id() == 0)
\t\t\t{
\t\t\t\tbase_rowid = __atomic_add_uint32(&kds_dst->nitems, count);
\t\t\t\tbase_usage = __atomic_add_uint64(&kds_dst->usage,  total_sz);
\t\t\t}
\t\t\t__syncthreads();
\t\t\trow_id += base_rowid;
\t\t\toffset += base_usage;
\t\t\tif (tupsz > 0)
\t\t\t{
\t\t\t\tkern_tupitem *__titem = (kern_tupitem *)
\t\t\t\t\t((char *)kds_dst + kds_dst->length - offset);

\t\t\t\tmemcpy(__titem, titem, titem->t_len);
\t\t\t\tKERN_TUPITEM_SET_ROWID(__titem, row_id);
\t\t\t\t__threadfence();
\t\t\t\tKDS_GET_ROWINDEX(kds_dst)[row_id] = offset;
\t\t\t}
\t\t\t__syncthreads();
\t\t}
\t\treturn;
\t}
'''
text = text[:i] + new_block + text[j:]
CU.write_text(text, encoding="utf-8")
print("patched row reconstruction fields")
