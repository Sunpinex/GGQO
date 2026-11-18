# GGQO 异构查询优化项目

## 项目入口

| 入口 | 文件 |
| --- | --- |
| 项目地图 | [PROJECT_MAP.md](PROJECT_MAP.md) |
| 阶段清单 | [ExperimentsChecklist.md](ExperimentsChecklist.md) |
| 文档索引 | [docs/README.md](docs/README.md) |
| 脚本索引 | [scripts/README.md](scripts/README.md)、[scripts/INDEX.csv](scripts/INDEX.csv) |
| 结果索引 | [results/README.md](results/README.md) |

## 当前进度

| 阶段 | 状态 |
| --- | --- |
| 1 环境与基线 | 已完成 |
| 2 计划描述与执行入口 | 已完成 |
| 3 注入能力与比较器 | 已完成 |
| 4 先导验证 | 已完成 |
| 5 标签与基线 | 已完成（2026-11-17） |
| 6 可微代价模型 | 已完成（2026-11-17，含 Pinned 边界与重扫限制） |
| 7 代价注入与并行度决策 | 已完成（2026-11-17） |
| 8 连续表示与估计器 | 已完成（2026-11-17） |
| 9 联合搜索器与注入 | 部分完成（联合循环未含融合/Pinned/方向） |
| 10 估计器训练与方向保真 | 部分完成（四组骨干训练与端到端子图未齐备） |
| 11 端到端评估与写作（一） | 未达验收（无独立测试集，主判据未达成） |

## 目录结构

```text
configs/      环境、数据划分与问题查询配置
docs/         阶段文档与索引（历史文档在 docs/_archive/）
results/      各阶段证据（早期探索结果在 results/_legacy/）
scripts/      各阶段核心入口（调试脚本在 _artifacts/scripts_stage*_debug/）
src/ggqo2/    执行入口、计划描述、记录、标签格式与代价模型
_artifacts/   归档：调试脚本、历史文档、旧结果
```

索引：

- [PROJECT_MAP.md](PROJECT_MAP.md)：目录、阶段与入口总览；
- [docs/README.md](docs/README.md)：按阶段列出全部文档；
- [scripts/README.md](scripts/README.md)：按阶段列出核心脚本；
- [results/README.md](results/README.md)：按阶段列出结果文件。

## 运行环境

- 服务器：PostgreSQL 17.11，端口 5433；
- PG-Strom 6.2.0，CUDA 12.8，四张 RTX 4090；
- 许可证：HeteroDB 试用许可，四张 GPU，有效期至 2027-02-28；
- 带许可证重启：`bash /home/xsy/GGQO/restart_db_licensed.sh`。

## 入口

```bash
# 模块入口
PYTHONPATH=src python -m ggqo2 --bench tpch --query-id 5 --mode native

# 标签采集与校验
python scripts/stage5_collect.py
python scripts/stage5_validate.py

# 清理后的回归
bash scripts/stage5_smoke_after_cleanup.sh
```

## 文档

从 [docs/README.md](docs/README.md) 进入。