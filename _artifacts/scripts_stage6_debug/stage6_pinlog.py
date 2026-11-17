#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pinned 规划条件拒绝原因日志。"""
from __future__ import annotations

from pathlib import Path

J = Path("/home/xsy/GGQO/pg-strom-master/src/gpu_join.c")
text = J.read_text(encoding="utf-8")


def rep(old: str, new: str):
    global text
    if old not in text:
        raise SystemExit(f"anchor missing: {old[:40]!r}")
    text = text.replace(old, new, 1)


rep("""\tif (pgstrom_cpu_fallback_elevel < ERROR)
\t\treturn NULL;
""", """\tif (pgstrom_cpu_fallback_elevel < ERROR)
\t{
\t\telog(LOG, "GGQO_PIN code=cpu_fallback");
\t\treturn NULL;
\t}
""")

rep("""\t\tif (__pp_inner->join_type == JOIN_RIGHT ||
\t\t\t__pp_inner->join_type == JOIN_FULL)
\t\t\treturn NULL;
""", """\t\tif (__pp_inner->join_type == JOIN_RIGHT ||
\t\t\t__pp_inner->join_type == JOIN_FULL)
\t\t{
\t\t\telog(LOG, "GGQO_PIN code=right_full");
\t\t\treturn NULL;
\t\t}
""")

rep("""\tif (OidIsValid(pp_inner->gist_index_oid))
\t\treturn NULL;
""", """\tif (OidIsValid(pp_inner->gist_index_oid))
\t{
\t\telog(LOG, "GGQO_PIN code=gist");
\t\treturn NULL;
\t}
""")

rep("""\tif (__pinned_inner_buffer_threshold_mb <= 0)
\t\treturn NULL;
""", """\tif (__pinned_inner_buffer_threshold_mb <= 0)
\t{
\t\telog(LOG, "GGQO_PIN code=threshold_off");
\t\treturn NULL;
\t}
""")

rep("""\tif (bufsz < inner_threshold_sz)
\t\treturn NULL;
""", """\tif (bufsz < inner_threshold_sz)
\t{
\t\telog(LOG, "GGQO_PIN code=bufsz bufsz=%.0f threshold=%zu rows=%.0f width=%d",
\t\t\t bufsz, inner_threshold_sz, inner_path->rows,
\t\t\t inner_target->width);
\t\treturn NULL;
\t}
\telog(LOG, "GGQO_PIN code=size_ok bufsz=%.0f rows=%.0f width=%d gpuscan=%d gpujoin=%d",
\t\t bufsz, inner_path->rows, inner_target->width,
\t\t pgstrom_is_gpuscan_path(inner_path),
\t\t pgstrom_is_gpujoin_path(inner_path));
""")

J.write_text(text, encoding="utf-8")
print("patched pinned logs")
