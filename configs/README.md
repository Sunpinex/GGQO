# 配置说明

| 文件 | 用途 |
| --- | --- |
| `server.yaml` | 数据库连接：主机、端口、用户、库名与 psql 路径 |
| `local.yaml` | Ubuntu 本地数据库连接与执行参数 |
| `env_local.json` | 本地运行记录的环境字段，由 `local.yaml` 选用 |
| `env_fixed.json` | 原有数据库配置使用的环境字段 |
| `splits.json` | 开发集、验证集与测试集划分 |
| `problem_queries.yaml` | 需要特殊处理的查询清单 |
| `stage9_system.json` | 阶段 9 联合搜索系统的固定参数 |
| `stage11_eval.json` | 评估协议：基线、重复次数、超时与统计规则 |
| `stage11b_joint.json` | 联合搜索入口的配置（结构采样、迭代与梯度步数） |

约定：

- 连接信息放在对应的环境配置中，脚本从配置读取主机与端口；
- 实验参数只改配置，不改脚本；
- 新增配置请在 `docs/工程约定.md` 登记。

## 本地单条查询验证

在 PostgreSQL 的 `tpch` 库导入 TPC-H 数据并启用 PG-Strom 后，从项目根目录运行以下命令。若使用不同的数据库角色，可通过 `PGUSER` 指定。每次验证使用独立的输出文件。

```bash
~/venvs/ggqo/bin/python -m ggqo --config configs/local.yaml \
  --bench tpch --query-id 6 --sql-file data/tpch_queries/tpch-06.sql \
  --mode gpu_on --reps 1 --out "results/smoke/tpch-q6-$(date +%Y%m%d-%H%M%S).jsonl"
```

检查记录的 `status` 为 `ok`，`timing.execution_ms` 有值，且 `actual.summary.gpu_nodes` 大于零。
