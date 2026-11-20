# GGQO

PostgreSQL 17.11 + PG-Strom 6.2.0 上的异构查询优化实验工程：通过会话级参数注入目标计划，研究设备、连接结构、驻留、融合与并行度的选择。

## 安装

```bash
python -m pip install -e .     # 安装包与依赖
make check                     # 编译检查与导入检查
make test                      # 不依赖数据库的单元测试
```

## 快速开始

```bash
# 命令行入口：运行单条查询
python -m ggqo --bench tpch --query-id demo \
    --sql-file data/tpch_queries/tpch-03.sql --mode native

# 运行第 1 组实验（需要数据库与空闲 GPU）
python scripts/stage4_tune_native.py
python scripts/stage4_paired_gap.py
```

实验入口见 `scripts/README.md` 与 `docs/八个实验.md`。

## 目录结构

```text
src/ggqo/       核心库：配置、执行、计划、标签、代价模型、估计器、表示与搜索
scripts/        八组实验入口与宿主补丁工具
configs/        连接、划分与实验配置
data/           TPC-H 22 条、TPC-DS 101 条查询 SQL
docs/           实验计划、工程约定与文档索引
results/        exp1–exp8 八组实验的结果
tests/          不依赖数据库的单元测试
```

## 八组实验

1. 结构档先导
2. 代价模型标定
3. 代价注入
4. 联合搜索
5. 方向训练
6. 独立测试集
7. 放置网格
8. 汇总与复现

定义见 `docs/八个实验.md`。

## 环境

- 数据库：PostgreSQL 17.11 + PG-Strom 6.2.0，端口 5433；
- 单卡模式：`/home/xsy/GGQO/restart_db.sh`；
- Python 环境：`/home/xsy/.conda/envs/ggqo/bin/python`；
- 依赖：`numpy`、`PyYAML`、`sqlglot`。

## 状态

八组实验已于 2026-11-20 全部运行，结果写入 `results/exp1`–`exp8`，汇总见 `docs/实验结果.md`。