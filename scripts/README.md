# 脚本索引

按实施阶段分组。每个阶段只保留复现实验结果所需的入口脚本；探索期的一次性脚本已移到 `_artifacts/scripts_stage*_debug/`。

## 阶段 2：计划描述与执行入口

| 脚本 | 用途 |
| --- | --- |
| `stage2_checks.py` | 计划描述与运行记录的格式检查 |
| `stage2_demo.py` | 端到端演示 |

## 阶段 3：注入能力与比较器

| 脚本 | 用途 |
| --- | --- |
| `stage3_patch.py` | 注入层源码补丁 |
| `stage3_inject_test.py` | 设备与结构注入测试 |
| `stage3_soft_check.py` | 软约束行为检查 |

## 阶段 4：先导验证

| 脚本 | 用途 |
| --- | --- |
| `stage4_pilot.py` | 信噪比与联合间隙先导 |
| `stage4_tune_native.py` | 原生参数调优基线 |
| `stage4_smoke.py` | 快速回归 |

## 阶段 5：标签与基线

| 脚本 | 用途 |
| --- | --- |
| `stage5_collect.py` | 标签采集 |
| `stage5_validate.py` | 标签校验 |
| `stage5_baselines.py` | 基线冻结 |
| `stage5_coverage.py` | 覆盖统计 |
| `stage5_fusion_map.py` | 融合映射 |
| `stage5_concurrency.py` | 并发与显存测量 |
| `stage5_subgraph.py` | 小子图参照 |
| `stage5_val_rehearsal.py` | 验证集预演 |
| `stage5_fallback_report.py` | 回退清单 |
| `stage5_accumulation.py` | 适配层累计规则 |
| `stage5_cost_equivalence.py` | 代价适配等价性 |
| `stage5_freeze.py` | 基线冻结记录 |
| `stage5_smoke_after_cleanup.sh` | 清理后回归 |

## 阶段 6：可微代价模型

| 脚本 | 用途 |
| --- | --- |
| `stage6_microbench.py` | 扫描与启动开销微基准 |
| `stage6_transfer.py` | 设备边界传输 |
| `stage6_parallel.py`、`stage6_parallel_fit.py` | 并行度与拟合 |
| `stage6_memory.py`、`stage6_peak_memory.py`、`stage6_peak_sampled.py` | 显存与峰值 |
| `stage6_concurrency.py` | 并发干扰 |
| `stage6_solver.py` | 并发循环求解与回退 |
| `stage6_residual.py` | 残差与数值检查 |
| `stage6_holdout.py` | 留出验证 |
| `stage6_scaling.py` | 规模外推 |
| `stage6_cache.py` | 缓存折减 |
| `stage6_bandwidth.cu`、`stage6_bandwidth_run.sh` | 纯带宽与批处理开销 |
| `stage6_pinned_verify.py`、`stage6_pinned_onegpu_verify.py` | Pinned 正确性与耗时 |
| `stage6_make_pindim.sh`、`stage6_make_build_big2.sh` | 重建标定用合成表 |
| `stage6_calib.sh`、`stage6_mp_compare.sh` | 单趟/多分区对照 |
| `stage6_threshold_scan2.sh`、`stage6_threshold_scan3.sh` | 阈值边界扫描 |
| `stage6_licensed_run.sh` | 带许可证重启并测多分区 |
| `stage6_partition_cap.sh` | 分区上限代码位置核对 |

## 阶段 7：代价注入与并行度决策

| 脚本 | 用途 |
| --- | --- |
| `stage7_calibrate_units.py` | 毫秒与 PostgreSQL 代价单位换算 |
| `stage7_candidates.py` | 候选路径代价、适配层等价与设备/结构耗时 |
| `stage7_subpath.py` | 子路径代价一致性 |
| `stage7_parallel_repeat.py` | 并行规则三次重复与阈值标定 |
| `stage7_run.py` | 统一入口：计划、定价、执行、回退 |
| `stage7_host_model.py` | 宿主侧模型定价补丁（已应用） |

## 项目运维

| 脚本 | 用途 |
| --- | --- |
| `make_splits.py` | 数据划分 |
| `project_smoke.sh`、`project_smoke2.sh` | 环境与阶段回归 |
| `project_cleanup_verify.sh` | 清理后验证 |
| `project_db_sizes.sh` | 数据库占用 |
| `repro_pinned_upstream.sh` | 上游 Pinned 问题复现 |

## 归档

| 目录 | 内容 |
| --- | --- |
| `_artifacts/scripts_stage3_debug/` | 注入构建与 Pinned 探测 |
| `_artifacts/scripts_stage4_debug/` | 连接顺序补丁实验 |
| `_artifacts/scripts_stage5_debug/` | 代价适配与分区实验 |
| `_artifacts/scripts_stage6_debug/` | Pinned 调试、CUDA 工具链与构建排查 |
| `_artifacts/scripts_stage7_debug/` | 注入探针、早期并行规则与构建修正 |
