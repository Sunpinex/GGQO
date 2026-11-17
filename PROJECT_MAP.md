# GGQO 项目地图

> 更新日期：2026-11-17
> 用途：给出项目目录、阶段交付与复现入口的唯一索引。

## 1. 目录结构

```text
26.10/
├─ configs/          冻结配置（阶段 9 系统版本等）
├─ docs/             阶段文档与专题文档
├─ results/          按阶段归档的实验结果（stage1_env … stage10，另有 _legacy）
├─ scripts/          实验脚本与工具（平铺，索引见 scripts/README.md）
├─ src/ggqo2/        连续表示、估计器、搜索器与代价模型
├─ _artifacts/       早期调试脚本与探针（非阶段交付）
├─ ExperimentsChecklist.md   阶段清单与状态
├─ ECList.md                  终稿方案（现行版本）
├─ MEMORY.md                  项目记忆与约定
└─ README.md                  项目入口
```

## 2. 阶段总表

| 阶段 | 文档 | 脚本数 | 结果数 | 状态 | 主要交付 |
| --- | --- | --- | --- | --- | --- |
| 1 环境与基线 | `docs/阶段1_*.md` 5 份 | 0 | 1 | 已完成 | 环境清单与启动入口 |
| 2 计划描述与执行入口 | `docs/阶段2_*.md` 4 份 | 2 | 2 | 已完成 | 计划描述与运行记录 |
| 3 注入能力与比较器 | `docs/阶段3_*.md` 3 份 | 3 | 4 | 已完成 | 合法候选与注入 |
| 4 先导验证 | `docs/阶段4_*.md` 2 份 | 3 | 7 | 已完成 | 方向信号与间隙先导 |
| 5 标签与基线 | `docs/阶段5_*.md` 13 份 | 13 | 16 | 已完成 | 标签、基线、融合映射 |
| 6 可微代价模型 | `docs/阶段6_*.md` 11 份 | 25 | 15 | 已完成 | 代价模型与设备边界 |
| 7 代价换算与注入 | `docs/阶段7_*.md` 4 份 | 6 | 6 | 已完成 | 代价注入与并行度 |
| 8 连续表示与估计器 | `docs/阶段8_*.md` 3 份 | 15 | 8 | 已完成 | 解码、估计器、注入 |
| 9 联合搜索器与注入 | `docs/阶段9_*.md` 2 份 | 73 | 36 | 已完成 | 搜索、投影、方向、融合候选 |
| 10 估计器训练与方向保真 | `docs/阶段10_*.md` 2 份 | 13 | 8 | 已完成（负结果） | 方向标签、四组对照、JOB 验证 |

## 3. 入口

| 入口 | 文件 |
| --- | --- |
| 阶段清单 | `ExperimentsChecklist.md` |
| 文档索引 | `docs/README.md` |
| 脚本索引 | `scripts/README.md`、`scripts/INDEX.csv` |
| 结果索引 | `results/README.md` |
| 阶段 9 系统版本 | `configs/stage9_system.json` |
| 阶段 9 覆盖入口 | `scripts/stage9_coverage.py` |
| 阶段 10 标签入口 | `scripts/stage10_labels_v2.py` |

## 4. 命名约定

- 脚本：`stage<N>_<主题>.py`，工具与一次性脚本用 `stage<N>_<主题>.sh`；
- 结果：`results/stage<N>/<主题>.json`，与脚本同名；
- 文档：`docs/阶段<N>_<主题>.md`，交接表单独命名；
- 配置：`configs/<用途>.json`。

## 5. 已归档内容

| 位置 | 内容 |
| --- | --- |
| `_artifacts/` | 早期调试脚本、探针与一次性工具 |
| `results/_legacy/` | 被现行阶段文档取代的旧结果 |

## 6. 已执行的整理

| 项 | 执行结果 |
| --- | --- |
| `scripts/stage9_system.py`、`scripts/stage9_system_warm.py` | 已移入 `_artifacts/scripts_stage9_legacy/` |
| 两份终稿方案 | 保留 `ECList.md`（含 2026-11-16 进度对照，现行版本）；`FINAL_PROPOSAL.md` 移入 `_artifacts/docs/FINAL_PROPOSAL_2026-11-11.md` |

## 7. 暂不执行

| 项 | 原因 |
| --- | --- |
| 55 个一次性脚本逐项归档 | 需逐项确认，避免误移可复现脚本 |
| 拆分 `scripts/` 子目录 | 脚本用两级父目录定位仓库根，拆分需逐个改路径 |
| 拆分 `docs/` 子目录 | 需重写大量交叉链接 |
