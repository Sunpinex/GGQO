# 项目地图

> 日期：2026-11-19
> 说明：工程化整理后的当前结构。

## 1. 顶层

| 路径 | 内容 |
| --- | --- |
| `src/ggqo/` | 核心库 |
| `scripts/` | 八组实验入口与宿主补丁 |
| `configs/` | 连接、划分与实验配置 |
| `data/` | TPC-H 22 条、TPC-DS 101 条查询 SQL |
| `docs/` | 实验计划、工程约定与结果摘要 |
| `results/` | `exp1`–`exp8` 实验输出 |
| `tests/` | 单元测试 |
| `pyproject.toml` | 包元数据、依赖与命令行入口 |
| `Makefile` | install / check / test / clean |
| `.gitignore` | 忽略缓存与构建产物 |

## 2. 核心库模块

| 模块 | 职责 |
| --- | --- |
| `config`、`db` | 连接与 psql 调用 |
| `plan`、`record`、`runner` | 计划摘要、运行记录、统一入口 |
| `labels` | 设备、构建侧、Pinned 标签 |
| `costmodel` | 扫描、连接、传输、缓存、Pinned、并行 |
| `estimator` | 线性基数估计器 |
| `representation` | 连续变量、解码与合法性 |
| `search` | 顺序评分、模拟退火、联合搜索、穷举 |
| `target`、`perturb` | 目标比较与单步扰动 |

## 3. 文档

| 文档 | 内容 |
| --- | --- |
| `README.md` | 项目入口与快速开始 |
| `docs/八个实验.md` | 八组实验定义 |
| `docs/工程约定.md` | 目录、命名、代码、实验与版本控制约定 |
| `scripts/README.md` | 脚本索引 |
| `configs/README.md` | 配置说明 |