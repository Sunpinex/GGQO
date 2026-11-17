# 归档目录

本目录保存被现行阶段文档取代的调试脚本、探针与一次性工具，不参与阶段交付。

| 子目录 | 内容 |
| --- | --- |
| `scripts_stage3_debug/` | 注入构建与 Pinned 探测 |
| `scripts_stage4_debug/` | 连接顺序补丁实验 |
| `scripts_stage5_debug/` | 代价适配与分区实验 |
| `scripts_stage6_debug/` | Pinned 调试、CUDA 工具链与构建排查 |
| `scripts_stage7_debug/` | 注入探针、早期并行规则与构建修正 |
| `probes/` | 环境、分区与计划核对探针 |
| `stage1_5_deadcode/` | 阶段 1–5 失效代码 |
| `scripts_stage9_legacy/` | 阶段 9 早期系统脚本（已被覆盖入口取代） |
| `docs/` | 终稿方案历史版本 |

归档规则：只移动，不删除；移动后在 `PROJECT_MAP.md` 记录去向。
