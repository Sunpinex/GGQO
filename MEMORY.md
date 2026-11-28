# 项目记忆

- 用户决定在原 GGQO 工作区继续重构。非核心文件统一放入 `archive/`，由用户决定何时清除。活动项目可独立于归档运行。
- 当前环境使用 `~/venvs/ggqo`。本机 PostgreSQL 17.12 与 PG-Strom 6.2.0 在 `127.0.0.1:5432` 提供 TPC-H SF1 数据。配置使用 `configs/local.yaml`。
- 本机 TPC-H 三组对照使用 `scripts/run_tpch_local.py` 和 `configs/tpch_sf1.yaml`。Q2、Q13、Q17、Q18、Q21 的会话调整在协议中记录。整理后已在不含 `archive/` 的项目副本中验证 22 条查询、66 条记录、核心测试和两个本机标定入口。输出在 `results_local/verification/archive-free.j4GIUv5v/`。
- 核心标定使用 `scripts/measure_bandwidth.sh` 与 `scripts/measure_scan_join.py`。本机实测参数和原始文件路径在 `configs/hardware_local.json`。旧代价模型作为对照基线。宽窄扫描、构建侧与探测侧独立数据仍需补测。
