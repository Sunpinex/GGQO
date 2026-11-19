# 结果目录

> 日期：2026-11-19
> 说明：旧结果已按用户要求删除。本目录按八组实验重建。

| 目录 | 实验 | 入口 |
| --- | --- | --- |
| `exp1_structure_gap/` | 结构档先导 | `scripts/stage4_paired_gap.py` |
| `exp2_cost_model/` | 代价模型标定 | `scripts/stage6_*.py` |
| `exp3_injection/` | 代价注入 | `scripts/stage7_*.py` |
| `exp4_joint_search/` | 联合搜索 | `scripts/stage11b_joint.py` |
| `exp5_direction/` | 方向训练 | `scripts/stage10_*.py` |
| `exp6_independent/` | 独立测试集 | `scripts/stage11_independent_pick.py` 等 |
| `exp7_grid/` | 放置网格 | `scripts/stage11_grid_pilot.py`、`stage11_grid_eval.py` |
| `exp8_summary/` | 汇总与复现 | `scripts/stage11_improved_stats.py`、`stage12_repro_check.py` |

约定：每组实验的结果写入对应目录，保留脚本原输出名；未达判据的结果如实保留。