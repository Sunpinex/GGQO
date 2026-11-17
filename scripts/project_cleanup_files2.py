#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""继续删除：逐项容错。"""
from __future__ import annotations

import glob
import os
import shutil
from pathlib import Path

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

for item in FILES:
    p = Path(item)
    if not p.exists():
        print("skip missing", item)
        continue
    try:
        p.unlink()
        print("deleted", item)
    except OSError as e:
        print("cannot delete", item, e)

for item in FATBIN_DIRS:
    p = Path(item)
    try:
        shutil.rmtree(p)
        print("deleted dir", item)
    except OSError as e:
        print("cannot delete dir", item, e)
