#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 6：重建内核支持行格式。"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/xsy/GGQO/pg-strom-master")
SVC = SRC / "src/gpu_service.c"
CU = SRC / "src/cuda_gpujoin.cu"

svc = SVC.read_text(encoding="utf-8")
svc = svc.replace(
    "else if (kds_nchunks > 1 && kds_src->format == KDS_FORMAT_HASH)",
    "else if (kds_nchunks > 1)", 1)
old_slots = "\tkds_nslots = KDS_GET_HASHSLOT_WIDTH(kds_nitems);\n"
new_slots = ("\tkds_nslots = (kds_src->format == KDS_FORMAT_HASH)\n"
             "\t\t? KDS_GET_HASHSLOT_WIDTH(kds_nitems) : 0;\n")
if old_slots not in svc:
    raise SystemExit("hash slot anchor not found")
svc = svc.replace(old_slots, new_slots, 1)
SVC.write_text(svc, encoding="utf-8")

cu = CU.read_text(encoding="utf-8")
assert_line = ("\tassert(kds_dst->format == KDS_FORMAT_HASH &&\n"
               "\t\t   kds_src->format == KDS_FORMAT_HASH);\n")
if assert_line not in cu:
    raise SystemExit("kernel assert anchor not found")

row_branch = '''
\tif (kds_src->format == KDS_FORMAT_ROW)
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
\t\t\t\t\t((const char *)kds_src + kds_src->length
\t\t\t\t\t - rowindex[index] - offsetof(kern_tupitem, t));
\t\t\t\ttupsz = MAXALIGN(offsetof(kern_tupitem, t) + titem->t.t_len);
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

\t\t\t\tmemcpy(&__titem->t, &titem->t, titem->t.t_len);
\t\t\t\tKERN_TUPITEM_SET_ROWID(&__titem->t, row_id);
\t\t\t\t__threadfence();
\t\t\t\tKDS_GET_ROWINDEX(kds_dst)[row_id]
\t\t\t\t\t= (offset - offsetof(kern_tupitem, t));
\t\t\t}
\t\t\t__syncthreads();
\t\t}
\t\treturn;
\t}
'''
cu = cu.replace(assert_line, row_branch + assert_line, 1)
CU.write_text(cu, encoding="utf-8")
print("patched row-format reconstruction")
