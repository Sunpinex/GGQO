# 结果索引

按实施阶段存放。根目录下的早期实验文件已移到 `_legacy/`。

## 阶段目录

| 目录 | 内容 |
| --- | --- |
| `stage1_env/` | 环境等价性检查 |
| `stage2/` | 计划记录与格式检查 |
| `stage3/` | 注入测试与交付物 |
| `stage4/` | 先导、连接顺序与调优基线 |
| `stage5/` | 标签 v3、覆盖、融合映射、并发与验证集预演 |
| `stage6/` | 微基准、传输、并行、显存、并发、求解、残差、留出、缓存、Pinned |
| `stage7/` | 代价换算、候选路径、入口对比、并行规则与留出 |
| `stage8/` | 连续表示、解码、估计器与注入 |
| `stage9/` | 联合搜索、离散化与首轮执行 |

## 阶段 6 关键文件

| 文件 | 内容 |
| --- | --- |
| `microbench.json` | 扫描与启动开销 |
| `transfer.json` | 设备边界传输 |
| `parallel.json`、`parallel_fit.json` | 并行度 |
| `memory.json`、`peak_memory.json`、`peak_sampled.json` | 显存与峰值 |
| `concurrency_model.json` | 并发干扰 |
| `solver.json` | 并发求解与回退 |
| `residual.json` | 残差与数值检查 |
| `holdout.json` | 留出与方向 |
| `scaling.json` | 规模外推 |
| `cache.json` | 缓存折减 |
| `pinned_verify.json`、`pinned_onegpu.json` | Pinned 正确性与耗时 |

## 阶段 7 关键文件

| 文件 | 内容 |
| --- | --- |
| `units.json` | 毫秒与 PostgreSQL 代价单位换算 |
| `candidates.json` | 候选路径代价、适配层等价与设备/结构耗时 |
| `subpath.json` | 子路径代价一致性 |
| `entry_runs.json` | 统一入口的 17 条查询对比 |
| `entry_fallback.json` | 模拟失败的回退样本 |
| `parallel_repeat.json` | 并行规则三次重复与留出 |

`_archive/` 保存阶段 7 早期的注入测试与并行规则版本。

## 阶段 8 关键文件

| 文件 | 内容 |
| --- | --- |
| `decode_tests.json` | 解码顺序与合法性 |
| `plan_consistency.json` | 真实计划的结构一致性 |
| `cardinality.jsonl` | 连接基数样本 |
| `estimator.json` | 基础估计器参数与指标 |
| `gradient.json` | 链式梯度与结构扰动 |
| `native_compare.json` | 估计器基数的原生规划器对照 |
| `inject_decode.json` | 解码计划的注入与结果一致性 |
| `injectability.json` | 逐层可注入性矩阵 |

## 阶段 9 关键文件

| 文件 | 内容 |
| --- | --- |
| `search_runs.json` | 搜索预算、候选数、执行与回退 |
| `device_runs.json` | 固定结构的设备枚举、两种注入与校准比 |
| `cache_fusion.json` | 缓存、融合与并行度的 8 种组合 |
| `cache_fusion_validate.json` | 新一批测量复核最优组合 |
| `selection.json` | 选择集、复核集与原生门禁 |
| `system_runs.json` | 端到端系统、探测复核与开销 |
| `memory.json` | 峰值显存与首次/后续执行耗时 |
| `system_warm.json` | 稳态口径的系统结果与门禁 |
| `gradient_search.json` | 梯度设备/驻留搜索与穷举对照 |
| `system_gradient.json` | 梯度搜索 + 融合候选 + 稳态门禁 |
| `structure_safe.json` | 结构候选、执行时限与回退 |
| `coverage.json` | 七条查询的覆盖结果 |
| `workingset.json` | 连接缓冲区工作集统计 |
| `transfer_estimate.json` | 行数乘宽度的传输估计 |
| `transfer_repro.json` | 阶段 6 传输用例复现 |
| `structure_rank.json` | 八顺序秩相关与成对排序 |
| `cpu_algos.json` | CPU 哈希、合并与嵌套循环对比 |
| `split_peak.json` | 开发/验证划分与峰值显存约束 |
| `cache_prep.json` | 缓存预建与稳态对比 |
| `dma_measured.json` | NVML PCIe 吞吐积分的实测 DMA |
| `structure_fit.json` | 结构代价拟合与排序检验 |
| `structure_data.json` | 五个顺序的稳态结构测量 |
| `structure_refit.json` | 特征筛选与留一误差 |
| `cold_restart.json` | 重启加 fadvise 的冷热 DMA |
| `config_overhead.json` | 配置切换会话开销 |
| `pinned_retest.json` | Pinned 阈值与设备强制复测 |
| `pinned_matrix.json` | Pinned 触发矩阵 |
| `pinned_effect.json` | Pinned 开/关的 DMA 与耗时 |
| `joint_search.json` | 联合搜索原型 |
| `structure_relax.json` | 结构松弛—离散间隙 |
| `direction.json` | 构建侧交换验证 |
| `fusion_flag.json` | 融合与预聚合开关组合 |
| `structure_heuristic.json` | 升序启发式与实测最优差距 |

## 阶段 10 关键文件

| 文件 | 内容 |
| --- | --- |
| `direction_labels.json` | 小子图方向标签与预测符号 |
| `direction_labels_v2.json` | 固定预算的 25 对方向标签 |
| `label_stats.json` | 可判定率、符号准确率与值误差 |
| `separation.json` | 歧义对与多最优对 |
| `four_variants.json` | 四组决策层对照 |
| `backbone.json` | 估计器骨干重训对照 |
| `job_eval.json` | JOB 子图端到端验证 |
| `active_sampling.json` | 主动采样负面对照 |

## 阶段 11 关键文件

| 文件 | 内容 |
| --- | --- |
| `inventory.json` | TPC-H 22 条覆盖与 JOB 对照清点 |
| `b4_baseline.json` | B4 强解耦基线四配置测量 |
| `ablation.json` | 阶段 11 消融汇总 |
| `scale.json` | SF10 尺度稳健性 |
| `truncation.json` | 搜索截断遗憾 |
| `summary.json` | 阶段 11 判据与结论汇总 |
| `power.json` | 功效分析 |
| `parallel.json` | 并行度单列 |
| `job_inventory.json` | JOB 113 条结构分类 |
| `job_plans.json` | JOB 113 条计划级 GPU 清点 |
| `estimator_replace.json` | 估计器替换对照 |
| `tpcds_inventory.json` | TPC-DS 99 条结构分类 |
| `tpcds_plans.json` | TPC-DS 99 条计划级 GPU 清点 |
| `tpcds_eval.json` | TPC-DS 抽样执行记录 |
| `tpcds_run.json` | TPC-DS 19 条简单查询执行结果 |
| `tpcds_b4.json` | TPC-DS 19 条 B4 强解耦对照 |

## 归档

`_legacy/` 保存早期探索性结果（策略搜索、设备映射、结构实验等），不参与阶段 6 验收。
