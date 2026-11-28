# 项目记忆

## 2026-11-19 重置

- 用户要求彻底整理：已删除旧阶段文档（`docs/` 69 个文件）、旧结果（`results/` 443 个文件，服务器约 22 MB）与 `_artifacts/`，未备份（用户明确选择“直接删除，不备份”）。
- 查询数据已保留到 `data/tpch_queries/`（22 条）与 `data/tpcds_queries/`（101 条）。
- 新结构：`docs/八个实验.md` 定义八组实验，`results/exp1`–`exp8` 为对应结果目录；`src/`、`scripts/`、`configs/`、`ECList.md` 保留。
- 八组实验按阶段核心实验重跑：结构档先导、代价模型、代价注入、联合搜索、方向训练、独立测试集、放置网格、汇总与复现。

## 工作方式约定（2026-11-18）

- 用户要求：不要做冒烟测试、分步验证或小规模试跑，直接跑正式实验；实验内部既有的结果摘要比对与计划核对保留。
- 服务器 `xsy@116.205.233.194:32522`（别名 ggqo-server），仓库 `/home/xsy/GGQO/repo`，Windows 工作区 `C:\Users\Administrator\Documents\26.10` 是镜像，改动需 scp 同步。
- 2026-11-18 13:58 的 TPC-DS 可行性探测在 query23 处使数据库连接中断，数据库于 14:00:33 自动重启；重启脚本 `/home/xsy/GGQO/restart_db_licensed.sh`。
- 测量口径：同一配置在“原生先测、候选后测”的固定顺序下会差出约 +10%（2026-11-18 实测）；本项目后续比较使用原生与候选随机交错、各取中位。
- 本机原生耗时随会话漂移明显（q10 在 363.8–495.4 ms 之间），单轮数字只作量级参考。
- GPU 与其他用户共享：2026-11-18 16:00 前后 GPU1–3 被 fsh、cxy、xzh、lxy 的任务占满（99%、20–32 GB），计时实验需等空闲窗口。
- 宿主已加 `pg_strom.fusion_map`（`relids=on|off`，按融合边界），源码与旧库备份在 `/home/xsy/GGQO/backup_11c/`；重建用 `make -C src -j16 && make -C src install`，再 `restart_db_licensed.sh`。
- 2026-11-18 的 11b、11c 工作已并入阶段 9 记录：清单第 9 行与阶段 9 交接表第 6 节为准；文件与结果保留原名，不再作为独立阶段。
- 阶段 4 于 2026-11-18 复核补测：q9、q10 复现 ≥15%（42.47%、31.53%），q5 未复现（−11.15%，另做 20 次交替确认原生更快）；三条中位 31.53%，阶段 4 恢复已完成。
- 阶段 4 四项交付要求同日补齐：并行参数调优（336 次，stock 最优 2927.1 ms，workers=0 慢 23.5%）；强解耦基线 12 条查询（结构档中位 8.08%、传输 10.21%、显存 0.57%）；传输真实字节（物化多 17.15–71.43 MiB、19.4–196.7 ms）；显存档重建为 M1–M3 三条全表连接（构建侧 801.09/91.55/68.67 MiB，Pinned 全部触发，间隙 38.01%/3.37%/−2.21%）。
- 原显存档 M01、M02 的 `completion.json` 构建侧为 0，实测计划无 GpuJoin，属空测；该结论由 `stage4_memory_metrics.py` 提供证据。
- 本地镜像可能落后于服务器：2026-11-18 发现 `results/stage4` 本地缺 10 个原始文件（含 `checks2.json`），判断文件是否存在前先查服务器。
- 宿主新增 `pg_strom.join_order_penalty`（默认 on）：阶段 9 加的 ×1e6 路径惩罚在关闭后才复现阶段 4 的硬前缀语义；默认开启时强制顺序会退化为 CPU 连接。补丁脚本 `scripts/stage4_join_order_penalty_patch.py`，备份在 `/home/xsy/GGQO/backup_stage4/`。
- 数据库当前为单卡开源模式（`restart_db.sh`，GPU0），恢复四卡用 `restart_db_licensed.sh`。
- 2026-11-18 阶段 9 解除结构固定升序、改生成树采样完成闭环验收：保留 4/7，中位 −0.49%、均值 −5.77%；q5 采样候选不可用，回退升序后仍慢于原生；七条结果与计划核对通过；规划 0.69–7.12 ms，峰值显存 6287–6379 MiB（单卡）；小子图 q3 −3.96%、q10 +3.28%。验收记录 docs/阶段9_验收记录.md，运行 results/stage9/system_run.json、subgraph_ref.json。
- 阶段 9 于 2026-11-18 完成：融合按边界门控连续变量进模型（FUSION_FACTOR=0.90，扣最后一个连接的工作集与跨界传输一次）；七条开发集系统运行保留 3 条（q10 −38.59%、q19 −9.19%、q12 −7.76%），中位 0%、均值 −7.93%，回退 4 条；松弛—离散间隙为 0（16000 步后 logits 饱和）。
- 阶段 12 于 2026-11-19 启动：已建 docs/阶段12_复现包.md（环境、宿主补丁、数据、配置、复现命令）与 docs/阶段12_证据索引.md（结论到结果/脚本/文档/版本）；终稿材料待写。
- 阶段 11 独立测试集（2026-11-19）：从 TPC-DS 未使用的 68 条中按支持空间筛出 34 条（3 条结果不一致剔除），31 条有效；选优阶段中位 −26.84%、p=0.00088，3 次复核后中位 −23.22%、对 B4 p=0.19929 不显著、对原生 p=3e-05；改用原生结构上的 16 种放置组合（设备×融合×预聚合×并行）后，31 条含 10 条试点查询，严格未见 21 条为：中位 −20.27%、对 B4 p=0.04381、对原生 p=0.00051，主判据满足但接近门槛；收益来自放置交互，联合搜索结构变量无额外增益。
- 阶段 10 于 2026-11-19 补齐：四组骨干版本各训独立骨干（four_systems.json，构建侧改用累积中间结果计价，此前三种骨干指标相同是因为估计器不影响代价）；TPC-DS 三条可执行（query12_pg 61.8 对 61.7、query13 81.0 对 121.7、query15 148.0 对 124.2 ms，结果一致）；状态统一为已完成（负结果）。
- 阶段 7 于 2026-11-18 复核：按方案 §4.9 补做收益阈值规则，修正并行定价后 θ=0.005 的训练/留出准确率 0.667/0.6、17 条总耗时 5170.2 ms，均不如表大小规则（0.917/1.0、5055.7 ms），保留表大小规则并登记偏差；负结果见 `results/stage7/gain_rule.json`。
- `costmodel.join_ms` 已改为设备相关：只有 CPU 连接随 worker 缩放，GPU 连接保持串行（2026-11-18 修正）。

## 本机 DSH 的形态（2026-11-17 核实）

- 运行中的宿主是**官方桌面客户端**（Electron），进程名 `DeepSeek Harness`，安装目录
  `C:\Users\Administrator\AppData\Local\Programs\DeepSeek Harness`；GUI 地址 `http://127.0.0.1:63380`。
- 桌面端读取的 profile 是 `desktop`（`C:\Users\Administrator\.dsh\profiles\desktop`），
  不是 `web`（`profiles\web` 是另一套，与本窗口无关）。
- 宿主版本 `0.2.1-rc.3`，自带 Node `24.21.0`、pnpm `11.28.5`。

## 桌面端安装 DSH 插件的可行通道

- `dsh.cmd` 位于 `...\resources\runtime\cli\bin\dsh.cmd`，它调用 app.asar 内
  `@deepseek-ai/dsh-desktop-host/lib/cli.js`，并设置 `manageDesktopProfile: true`。
- 因此这个 CLI **可以**管理 `desktop` profile：`dsh plugin --profile desktop add <包名>`
  会走宿主的 pnpm，并在成功后把包名追加到 profile `package.json` 的 `dsh.profile.bundles`。
- 用同一 CLI 直接 `--profile desktop` **启动**或 `--dump-config` 会被拒绝，报
  `error: profile "desktop" is managed exclusively by the Electron application`；这条限制只作用于启动路径。
- 宿主对 `dsh.profile.bundles` 的变化会热重载宿主侧插件（路由立刻可用）；
  但桌面壳的 index 注入行是**宿主启动时一次性收集**的，前端脚本要等**完全退出客户端重开**才会注入，
  仅刷新页面不够。

## 已安装插件

- `dsh-whale-widget@0.4.2`（小鲸鱼记账挂件，上游仓库 `MeteorNOX/DeepSeek-Balance-Whale-Widget`，
  GitHub 最新发布版 v0.4.2，发布提交 `5247dd68`，npm 同版本）。
- 落地位置：`C:\Users\Administrator\.dsh\profiles\desktop\node_modules\dsh-whale-widget`。
- 卸载：`dsh plugin --profile desktop remove dsh-whale-widget`。

## 2026-11-27 Ubuntu 实机依赖

- 本机 Ubuntu 26.04.1，NVIDIA GeForce RTX 5060 Ti，驱动 595.99.02。Codex 沙箱外可访问 GPU。
- 用户级 PostgreSQL 客户端 18.6 位于 `~/.local/opt/ggqo-postgresql-client-18`，`~/.local/bin` 提供 `psql` 和 `pg_isready`。GGQO 已从 PATH 找到客户端。`configs/local.yaml` 对应的 `127.0.0.1:5432` 无 PostgreSQL 服务监听。
- CUDA 编译器 13.2.51 和 GCC 14.4 位于 `~/.local/opt/ggqo-cuda-13.2` 的独立 Conda 环境，`~/.local/bin/nvcc` 可直接调用。已用 `-arch=sm_120` 编译并在实机运行 `scripts/stage6_bandwidth.cu`，验证 15 条测量记录。
- 已从 PostgreSQL 官方软件源安装用户级 PostgreSQL 17.12，实例数据在 `~/.local/share/ggqo-postgresql-17/data`。`ggqo-postgresql.service` 随用户登录启动，只监听 `127.0.0.1:5432`，使用 SCRAM 认证。GGQO 通过 `configs/local.yaml` 连接 `tpch`、`tpcds`、`job`，三个库的 `SELECT 1` 均通过。后续需导入基准数据并安装 PG-Strom。
- 已将 TPC-H SF1 八表导入本机 `tpch` 并执行 `ANALYZE`。DBGen 自报 3.0.0，`lineitem` 有 6,001,215 行。PG-Strom 6.2.0 使用 HeteroDB 提交 `779a74927314efa514eea84fd08a1adc51a88783` 构建，由 `ggqo-postgresql.service` 启动时加载，并在 `tpch` 启用。GGQO Q6 记录为 `status=ok`，计划含 1 个 `GpuPreAgg` 节点，执行耗时 297.564 ms，结果摘要与 CPU 一致。记录位于 `results_local/smoke/tpch-q6-20261127-171808.5kufml/gpu.jsonl`。

## 2026-11-28 本机标定与 TPC-H 批量验收

- 本机参数记录在 `configs/hardware_local.json`。16、64、256 MiB 传输带宽中位数为 H2D 14.03 GB/s、D2H 14.48 GB/s。扫描用七种表规模，GPU 连接用四种构建缓冲区规模。
- 本机 PostgreSQL 的 `tpch` 库新增 `partsupp(ps_partkey)` 和 `lineitem(l_partkey,l_suppkey,l_shipdate)` 索引，改善 Q2、Q17 和 Q20 的相关子查询查找。
- 批量验收覆盖 TPC-H SF1 全部 22 条查询。CPU、原生 PG-Strom 和偏向 GPU 的设置各 5 次，共 330 条通过验收记录。两种启用 PG-Strom 的设置中，每条记录均有 GPU 节点。三种设置的结果摘要均一致。
- 会话调整：Q2 关闭 GPU 连接和预聚合，Q13 关闭 GPU 连接，Q17 和 Q18 关闭 GPU 预聚合，Q21 三种设置均关闭嵌套循环。保留各批原始记录。验收汇总在 `results_local/batch/tpch-sf1-acceptance-20261128/summary.json`。

## Ubuntu 工作区的 Git 历史

- 当前 Ubuntu 工作区接入 Gitee 上游历史，`local-ubuntu` 起点为 `origin/master` 的 `b5f98a2`。现有 `master` 跟踪上游基线。
- `results_local/` 与 `.idea/` 通过本机仓库的 `.git/info/exclude` 保留在工作目录。既有标定配置、执行入口和迁移说明进入本地提交。
