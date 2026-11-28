# GGQO

GGQO 用于在 PostgreSQL 和 PG-Strom 上验证 CPU、GPU 执行计划并研究异构查询代价。本机实验从本目录运行。

| 目录 | 内容 |
| --- | --- |
| `src/ggqo/` | 执行、计划解析、记录、代价模型、基数估计和搜索 |
| `scripts/` | 本机批量、带宽与扫描连接标定、查询划分 |
| `configs/` | 本机连接、实验设置、划分、硬件标定 |
| `data/` | 22 份 TPC-H 查询和 101 份 TPC-DS 查询 |
| `tests/` | 核心包和执行回归测试 |
| `docs/` | 实验设计和代价模型重构方案 |
| `results_local/` | 本机输出和当前标定原始数据 |

## 本机实验

数据库连接配置在 `configs/local.yaml`。先运行单条查询，核对实际设备和结果，再启动批量。

```bash
stamp=$(date +%Y%m%d-%H%M%S)
~/venvs/ggqo/bin/python -m ggqo --bench tpch --query-id 6 \
  --sql-file data/tpch_queries/tpch-06.sql --mode gpu_on --reps 1 \
  --out "results_local/smoke/tpch-q6-$stamp.jsonl"

~/venvs/ggqo/bin/python scripts/run_tpch_local.py --query 6 --reps 1 \
  --out "results_local/batch/tpch-$stamp"
```

批量入口使用 `configs/tpch_sf1.yaml`，交错运行纯 CPU、默认规划和偏向 GPU 三种设置。省略 `--query` 会运行全部 22 条 TPC-H 查询。写入结果时请为 `--out` 指定新路径。

## 本机标定与测试

```bash
stamp=$(date +%Y%m%d-%H%M%S)
scripts/measure_bandwidth.sh --out "results_local/calibration/bandwidth-$stamp.csv"
~/venvs/ggqo/bin/python scripts/measure_scan_join.py \
  --out "results_local/calibration/scan-join-$stamp.json"
~/venvs/ggqo/bin/python -m pytest -q tests
```

`make_splits.py` 用于重新生成实验划分，要求通过 `--out` 指定新文件。运行时读取项目内已有的 `configs/splits.json`。

## 历史归档

旧服务器脚本、阶段说明及过往结果保存在本机 `archive/` 中，沿用原相对路径。找回文件时可查阅本机的 `archive/ARCHIVE.md`。
