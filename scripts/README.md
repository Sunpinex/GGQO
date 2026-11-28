# 脚本索引

> 日期：2026-11-19
> 说明：`scripts/` 保留扁平结构，因为脚本之间直接以模块名互相导入（例如调优脚本导入 `stage4_smoke`）。按用途分类如下。

## 1. 八组实验的入口

| 实验 | 入口脚本 |
| --- | --- |
| 1 结构档先导 | `stage4_tune_native.py`（原生调优）、`stage4_paired_gap.py`（配对间隙） |
| 2 代价模型标定 | `stage6_microbench.py`、`stage6_transfer.py`、`stage6_parallel.py`、`stage6_parallel_fit.py`、`stage6_memory.py`、`stage6_concurrency.py`、`stage6_solver.py`、`stage6_residual.py`、`stage6_holdout.py`、`stage6_scaling.py`、`stage6_cache.py`、`stage6_pinned_verify.py` |
| 3 代价注入 | `stage7_calibrate_units.py`、`stage7_candidates.py`、`stage7_subpath.py`、`stage7_parallel_repeat.py`、`stage7_run.py` |
| 4 联合搜索 | `stage11b_joint.py` |
| 5 方向训练 | `stage10_labels_v2.py`、`stage10_label_stats.py`、`stage10_separation.py`、`stage10_four_variants.py`、`stage10_backbone.py`、`stage10_four_systems.py`、`stage10_job_eval.py`、`stage10_active_sampling.py` |
| 6 独立测试集 | `stage11_independent_pick.py`、`stage11_tpcds_graph.py`、`stage11_tpcds_eval.py`、`stage11_validate.py`、`stage11_b4_extra.py`、`stage11_significance.py` |
| 7 放置网格 | `stage11_grid_pilot.py`、`stage11_grid_eval.py` |
| 8 汇总与复现 | `stage12_summary.py`、`stage12_repro_check.py` |

## 2. 宿主补丁工具

| 脚本 | 作用 |
| --- | --- |
| `stage3_patch.py` | 注入层源码补丁 |
| `stage4_join_order_penalty_patch.py` | `join_order` 与 `join_order_penalty` |
| `stage7_host_model.py` | `model_costs` 定价 |
| `stage8_cardinality_patch.py`、`stage8_cardinality_build.sh` | 基数接口 |
| `stage9_build_side_patch.py` | 构建侧口径 |
| `stage11c_fusion_map_patch.py` | 按边界的融合开关 |

补丁脚本会修改 `/home/xsy/GGQO/pg-strom-master/src`，执行后用 `make -C src -j16 && make -C src install` 重建。

## 3. 数据采集与标签

`stage5_*.py` 共 12 个：标签采集、校验、覆盖、融合映射、并发测量、小子图参照、验证集预演、回退清单、适配层等价与累计规则、基线冻结。

## 4. 其余脚本

`stage2_*`、`stage3_*`、`stage8_*`、`stage9_*`、`stage11_*` 中未被上面列出的脚本，属于阶段实施期的采集、诊断与对照工具。它们仍以原名保留，便于按阶段回溯；不作为八组实验的入口。

## 5. 约定

- 所有脚本从仓库根目录执行，内部用 `Path(__file__).resolve().parent.parent` 定位根目录；
- 结果统一写入 `results/expN_*/`；
- 新增脚本请在本索引中登记，并注明所属实验。

## 6. Ubuntu 本机硬件标定

带宽测试需要 CUDA 编译器和可访问的 GPU。扫描和连接微基准需要已导入 TPC-H 数据的本地 PostgreSQL，以及可用的 PG-Strom 执行计划。

```bash
mkdir -p results/calibration
stamp=$(date +%Y%m%d-%H%M%S)
(set -o noclobber; scripts/stage6_bandwidth_run.sh > "results/calibration/bandwidth-$stamp.csv")
~/venvs/ggqo/bin/python scripts/stage6_microbench.py \
  --config configs/local.yaml --gpu-mode planner \
  --out "results/calibration/microbench-$stamp.json"
```

带宽表的 `size_mb` 以 MiB 为单位，`gb_per_s` 以十进制 GB/s 为单位。脚本返回非零状态时，检查错误和已生成记录，再决定是否重跑。
