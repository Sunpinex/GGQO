#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""修正 pgstrom_model_costs 的定义位置。"""
from pathlib import Path

p = Path("/home/xsy/GGQO/pg-strom-master/src/main.c")
text = p.read_text(encoding="utf-8")
text = text.replace("bool\t\t\t\t\tpgstrom_model_costs = false;\n\n", "")
anchor = "char\t\t\t\t   *pgstrom_cost_override = NULL;"
if anchor in text:
    text = text.replace(anchor, anchor + "\nbool\t\t\t\t\tpgstrom_model_costs = false;", 1)
else:
    raise SystemExit("global anchor not found")
p.write_text(text, encoding="utf-8")
print("fixed global definition")
