# 配置说明

| 文件 | 用途 |
| --- | --- |
| `server.yaml` | 数据库连接：主机、端口、用户、库名与 psql 路径 |
| `local.yaml` | 本地开发连接（默认关闭） |
| `env_fixed.json` | 运行记录里固定的环境字段 |
| `splits.json` | 开发集、验证集与测试集划分 |
| `problem_queries.yaml` | 需要特殊处理的查询清单 |
| `stage9_system.json` | 阶段 9 联合搜索系统的固定参数 |
| `stage11_eval.json` | 评估协议：基线、重复次数、超时与统计规则 |
| `stage11b_joint.json` | 联合搜索入口的配置（结构采样、迭代与梯度步数） |

约定：

- 连接信息只放在 `server.yaml`，脚本不硬编码主机与端口；
- 实验参数只改配置，不改脚本；
- 新增配置请在 `docs/工程约定.md` 登记。
