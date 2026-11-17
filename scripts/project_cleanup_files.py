#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按已确认清单删除服务器上的构建树与临时文件。"""
from __future__ import annotations

import glob
import os
import shutil
from pathlib import Path

DIRS = [
    "/home/xsy/GGQO/pg-strom-clean",
    "/home/xsy/GGQO/pg-strom-upstream",
    "/home/xsy/GGQO/heterodb-extra",
    "/home/xsy/GGQO/heterodb-extra-66",
    "/home/xsy/heterodb-extra-66",
]
FILES = [
    "/tmp/domain_confirmation_20261004_results.tar.gz",
    "/tmp/mc_pull_20261021_data.tar.gz",
    "/tmp/mc_pull_20261021_logs.tar.gz",
    "/tmp/pgstrom-master.tar.gz",
    "/tmp/pgstrom-v6.2.0.tar.gz",
    "/tmp/heterodb-extra.deb",
    "/tmp/heterodb-extra-66.deb",
]
FILES += glob.glob("/home/xsy/heterodb-extra_*.deb")
FATBIN_DIRS = glob.glob("/home/xsy/GGQO/pgdata/.pgstrom_fatbin_build_*")


def size_of(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


def inside_allowed(path: Path) -> bool:
    p = str(path.resolve())
    return p.startswith("/home/xsy/GGQO/") or p.startswith("/home/xsy/") or p.startswith("/tmp/")


freed = 0
for item in DIRS + FILES + FATBIN_DIRS:
    path = Path(item)
    if not path.exists():
        print("skip missing", item)
        continue
    if not inside_allowed(path):
        raise SystemExit("refuse outside allowed roots: " + str(path))
    sz = size_of(path)
    print(f"delete {item}  {sz/1024/1024:.1f} MB")
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    freed += sz

print(f"freed {freed/1024/1024/1024:.2f} GB")
