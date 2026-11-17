#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""打印并行规则逐查询结果。"""
import json

d = json.load(open("/home/xsy/GGQO/repo/results/stage7/parallel_features.json"))
th = d["best_single"]["threshold"]
for c in sorted(d["cases"], key=lambda x: x["query"]):
    mr = c["serial"]["max_rel_rows"]
    dec = "par" if mr >= th else "ser"
    print(f'q{c["query"]}\t{c["serial_ms"]}\t{c["parallel_ms"]}\t{c["actual_gain"]}\t{mr}\t{dec}')
