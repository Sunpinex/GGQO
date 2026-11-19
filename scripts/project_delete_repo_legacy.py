#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""删除仓库内旧归档副本。"""
from __future__ import annotations

import shutil
from pathlib import Path

p = Path(__file__).resolve().parent.parent / "_artifacts" / "legacy_v16"
if not p.exists():
    print("missing", p)
    raise SystemExit(0)
size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
print(f"delete {p}  {size/1024/1024:.1f} MB")
shutil.rmtree(p)
print("deleted")
