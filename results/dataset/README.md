# 实验数据包（results/dataset）

版本：final-2026-11-16-v16

## 文件
| 文件 | 内容 |
| --- | --- |
| `t1_ladder.csv` | §9.5 第 2 级四行表：构造族 8 条（V1/V2）与 30 条（V2）的设备/结构/并行/联合 |
| `t2_metrics.csv` | §9.4：中位比、p90/p99、regret、Wilcoxon p、Holm p、效应 r |
| `t3_structure.csv` | P3 结构根因：每条查询的命中、pred_gap、Spearman |
| `t3b_structure40.csv` | 40 条扫描 + 留出确认（4 条 ≥15%） |
| `t4_concurrency.csv` | 挑战三消融：可加 vs 倍率模型的 regret |
| `t5_decoupled.csv` | 强解耦基线逐查询结果 |
| `t6_pilot.csv` | §9.6 三档先导 |
| `t7_large_sample.csv` | n=30 大样本（设备/并行/联合） |
| `t8_claims.csv` | 主张对照：成立 / 降级 / 否定 |
| `t9_sf10.csv` | SF10 四行表（n=12，含汇总行：降幅/中位比/p/Holm/r） |
| `t10_multipass.csv` | 多趟：divisor vs 不分区/1GB 分区耗时 |
| `t11_place.csv` | 数据放置：native/place/place_par |
| `t12_device_guard.csv` | 设备守卫阈值扫描 |
| `t13_holdout.csv` | TPC-DS 留出集：门挡与模型 margin |
| `t14_joint_oracle.csv` | SF10 联合 oracle（结构×配置穷举） |
| `t15_decoupled_probe.csv` | 结构探测 vs 强解耦基线（11 靶心） |
| `t16_gate_relax.csv` | 门挡放宽（11 靶心，关掉门按模型切 cpu/inj） |
| `t17_runtime_guard.csv` | 运行时规模守卫（native<200ms 不切） |
| `t18_unified.csv` | 统一流程端到端（15 条，结构+设备+守卫） |
| `t19_unified_sf10.csv` | SF10 端到端（12 条，放置+并行） |
| `t20_summary.csv` | native/单维/统一流程汇总（build_summary.py） |
| `t21_tree_est.csv` | 树估计器指标 |
| `t22_soft_targets.csv` | 软搜索 11 靶心（训练内） |
| `t23_soft_heldout.csv` | 软搜索留出 6 条（分布外） |
| `t24_hybrid.csv` | 混合方案（模型排序+top-2 验证） |
| `t25_qagnostic.csv` | query-agnostic 特征结果 |
| `t26_synth_pilot.csv` | 合成数据判据实验（留出 6 条） |
| `t27_rank_loss.csv` | 排序损失（pairwise，未收敛） |
| `t28_policy_targets.csv` | 软规划器+PG 守卫+1 次验证（11 靶心） |
| `t29_policy_heldout.csv` | 同策略（留出 6 条） |
| `t30_policy_stats.csv` | 策略显著性（Wilcoxon/效应量） |
| `t31_e2e_tpcds15.csv` | TPC-DS 15 条端到端（策略版 +21.8%） |
| `t32_policy_deep.csv` | 嵌套 FROM 解析后的策略（守卫拦截） |
| `t33_policy_synth25.csv` | 合成 25 条分布外（+13.0%，p=0.002） |
| `t34_joint_pipeline.csv` | 四维联合管线（交错配对，+36.8%） |
| `t35_spanning_tree.csv` | §4.2 生成树（有环图 1.13–1.29×） |
| `t36_duality_ablation.csv` | §3.2 放置维消融（pinned 主导） |
| `t37_multipass_synth.csv` | §5.2 合成多趟（14.4GB 时 −28%） |
| `t38_diff_estimator.csv` | §6 可微估计器 v1（q-error 25.6 vs 8.5） |
| `t39_truncation.csv` | §9.7 截断曲线 |
| `t40_joint_methods.csv` | §4.3/4.5 联合方法指标 |
| `t41_diff_estimator_final.csv` | §6 三次尝试定论（25.3 vs PG 8.5） |
| `t42_devmap_search.csv` | §4.5 逐算子设备搜索（构造 3 条） |
| `t43_devmap_model.csv` | §4.5 模型 vs 实测（4/6） |
| `t44_joint_v3.csv` | 联合管线 v3（+43.6%，0 回退） |
| `t45_s92_screening.csv` | §9.2 目标场景筛选（放大 1.2–3.1×） |
| `t46_decoupled_baseline.csv` | §9.6 强解耦基线（+15.7%） |
| `t47_joint_wide.csv` | 联合 v3+宽搜索（+57.4%，中位 21.8%） |
| `t48_devmap_policy.csv` | 逐算子设备策略（+4.0%，0 回退） |
| `dataset.json` | 上述关键数字的机器可读汇总 |

## 一句话结论
4 卡 PG-Strom v16（§9.6 协议完成版）：联合 v3+宽搜索 **+57.4%、中位 21.8%、p=0.0020**；双主对照：原生 0%、强解耦 +15.7%；**§9.2 目标子集几乎为空**（放大仅 q29 3.11×、多趟 0）→ §1.4 降级成立。逐算子设备更正为可用（26–36%、q03 −86%、模型 4/6）。方法学（§6 25.3 vs PG 8.5、§7 +1.5%）为负。

## 复现
```
cd /home/xsy/GGQO/repo && export GGQO_CONFIG=configs/server.yaml
PY=/home/xsy/.conda/envs/ggqo/bin/python
$PY experiments/large_sample.py --rounds 2 --reps 4          # t7（约 25 分钟）
$PY experiments/transfer_recheck.py --reps 3 --rounds 2       # 传输档（约 10 分钟）
$PY experiments/structure_scan40.py --n 40 --reps 2 --rounds 2
$PY experiments/structure_confirm.py --reps 5 --rounds 2
$PY experiments/p5_decoupled.py --reps 3 --rounds 2           # 强解耦（约 20 分钟）
$PY experiments/struct_probe.py --rounds 2 --reps 3           # 结构探测（约 5 分钟）
$PY experiments/multipass_pilot.py                            # 多趟/分区（约 4 分钟）
$PY experiments/place_system.py                               # 放置（约 8 分钟）
$PY experiments/sf10_ladder12.py                              # SF10 四行表（约 15 分钟）
$PY experiments/device_guard.py                               # 设备守卫（离线，秒级）
$PY experiments/metrics_p2.py                                 # t2（不执行查询）
$PY scripts/build_dataset.py                                  # 重新生成本包
```
V2 模型：在命令前加 `GGQO_MODEL_V2=1`。

## 未完成
- §9.5 第 4 级：方向保真训练
- §9.3 离线联合最优参照（结构×设备穷举）
- §9.4 显存/带宽可行性占比、方向余弦
- SF10/SF50 多趟与跨尺度复测（需更大构建侧或多卡许可）
