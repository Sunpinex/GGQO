# GGQO

GGQO 用于在 PostgreSQL 和 PG-Strom 上验证 CPU、GPU 执行计划并研究异构查询代价。本机实验从本目录运行。

| 目录 | 内容 |
| --- | --- |
| `src/ggqo/` | 执行、计划解析、记录、可微异构代价模型、连续表示、基数估计、联合搜索与方向保真训练 |
| `scripts/` | 本机批量执行、带宽与阶段 6–11 标定、训练、盲测、消融与稳健性脚本 |
| `configs/` | 本机连接、实验设置、查询划分、阶段 6/8/9/10 冻结参数与权重检查点 |
| `data/` | 22 份 TPC-H 查询、101 份 TPC-DS 查询、113 份 JOB 查询及阶段诊断 SQL |
| `patches/` | PG-Strom 6.2 宿主补丁（阶段 5 冻结补丁、阶段 7 代价适配与阶段 8 基数注入增量补丁） |
| `tests/` | 核心包、可微代价模型、宿主适配、联合表示、联合搜索与方向保真单元测试（57 项） |
| `docs/` | 实验设计、代价模型方案、Felix 对比与阶段 5–11 交接表 |
| `results/` | 阶段 5 冻结产物及校验清单 |
| `results_local/` | 本机实验输出与阶段 6–11 实机验收、盲测及消融产物（不入 Git） |

## 本机实验

数据库连接配置在 `configs/local.yaml`。先运行单条查询，核对实际设备和结果，再启动批量。

```bash
stamp=$(date +%Y%m%d-%H%M%S)
~/venvs/ggqo/bin/python -m ggqo --bench tpch --query-id 6 \
  --sql-file data/tpch_queries/tpch-06.sql --mode gpu_on --reps 1 \
  --out "results_local/smoke/tpch-q6-$stamp.jsonl"

~/venvs/ggqo/bin/python scripts/run_tpch_local.py --query 6 --reps 1 \
  --out "results_local/batch/tpch-$stamp"
```

批量入口使用 `configs/tpch_sf1.yaml`，交错运行纯 CPU、默认规划和偏向 GPU 三种设置。省略 `--query` 会运行全部 22 条 TPC-H 查询。写入结果时请为 `--out` 指定新路径。

## 指定算子设备

单查询入口的 `--device-map` 使用 SQL 的表别名。表没有写别名时使用表名。多个指令以分号连接。

| 指令 | 对应算子 |
| --- | --- |
| `scan:l=gpu` | 别名为 `l` 的表扫描 |
| `join:l+o=cpu` | 左输入是 `l`、右输入是 `o` 的连接 |
| `join:l,o=cpu` | 输入由 `l` 和 `o` 组成的连接，左右顺序由规划器选择 |
| `preagg:l,o=cpu` | 以 `l` 和 `o` 为输入的预聚合 |

以下命令指定 TPC-H Q12 的两次扫描走 CPU。GPU 哈希连接使用 `lineitem` 作为外侧探测输入，使用 `orders` 作为内侧构建输入，聚合走 CPU。

```bash
stamp=$(date +%Y%m%d-%H%M%S)
~/venvs/ggqo/bin/python -m ggqo --bench tpch --query-id 12 \
  --sql-file data/tpch_queries/tpch-12.sql --mode par_off --reps 1 \
  --device-map 'scan:lineitem=cpu;scan:orders=cpu;join:lineitem+orders=gpu;preagg:lineitem,orders=cpu' \
  --out "results_local/tpch-q12-device-$stamp.jsonl"
```

CPU 顺序扫描可以为显式指定连接方向的串行两表 GPU 哈希内连接提供外侧行。执行计划保留 CPU 外表扫描子节点。`GpuJoin` 记录收到的行数和序列化数据包字节数。

对于显式指派的普通基表哈希内连接，外侧也可以保留独立的 `GpuScan`。PostgreSQL 在扫描节点应用 CPU 过滤，`GpuJoin` 再接收通过过滤的行。执行计划用 `Outer Tuple Source` 标识这条路径。并行计划要求两侧扫描可分工，`GpuJoin` 汇总参与进程的行数和字节数。

GPU 指派要求 `pg_strom.cpu_fallback=off`。指令对应的节点缺失或设备不符时，执行会报出该指令。GPU 预聚合仍可能由 CPU 完成最终聚合。指令使用当前查询的 SQL 别名，避免跨查询块重名。

规划器按指派的左右输入筛选同一组表的 GPU 连接候选。对于平坦内连接，GPU 候选也须保留目标要求的下层连接子树。

`--target-plan` 可读取 `ggqo.plan.v1` JSON，`-` 表示从标准输入读取。顶层 `operators` 记录算子的 `kind`、`aliases` 和 `device`，连接可加有序 `input_aliases`、`algorithm` 和 `build_aliases`。`--fallback-native` 会把回退结果放进 `recovery`，原指派的失败状态仍保存在同一记录。

PostgreSQL 17 上，结构化指派可加 `--guc pg_strom.device_map_exact_join_order=on`，让规划器从底向上按目标的左右输入生成连接路径，并在生成时应用指定的 CPU 连接算法。目标须给出完整的有向连接树，输入须是顶层查询中的普通基表内连接。分区表、继承表、外部表、CTE 和 LATERAL 走常规入口。限定搜索独立记录，调优原生基线使用默认规划方式。

顶层 `workers` 要求实际启动指定数量的 worker。值为 0 时请求串行。正数设置查询的并行上限，并默认将 `parallel_setup_cost` 和 `parallel_tuple_cost` 置零以鼓励选择并行计划。显式设置的并行代价优先。指定 GPU 预聚合时，PG-Strom 优先考虑计划 worker 数符合请求的预聚合候选。运行器按实际启动数核验目标。

宿主改动保存在 [PG-Strom 6.2 补丁](patches/pg-strom-6.2-device-map.patch)，适用于上游提交 `779a74927314efa514eea84fd08a1adc51a88783`。在该版本源码根目录应用补丁后，重新编译 PG-Strom 的 `pg_strom.so`。

单卡 Pinned 两分区模式通过 `pg_strom.enable_single_gpu_pinned_multipass` 显式启用，默认关闭。适用范围为串行、单个构建侧的 GPU 哈希内连接。会话同时启用 Pinned 内表缓冲并设置 `pg_strom.max_async_tasks=1`。构建侧超过分区门槛并需要两个分区时，GPU 服务将分区写入 `/var/tmp` 的匿名文件，每个外表数据块依次探测两个分区，共用一个设备暂存区。分区写盘前，构建侧仍会在主机内存中保留已填满的缓冲区。上层执行器要求重新运行该扫描节点时会报错。服务日志记录分区字节数、显存分配和实际完成的探测。

阶段 4 的三条组合查询保存在 `data/stage4_queries/`。它们使用 TPC-H 的 `lineitem` 和独立模式 `ggqo_stage4_pinned_20261128` 中的合成宽表。

## TPC-DS

本机 `tpcds` 库使用 DSGen 4.0.0 生成的 SF1 数据。查询从 `data/tpcds_queries/` 读取。`configs/splits.json` 记录开发、验证和测试划分。阶段 5 使用开发集和验证集。

阶段 5 的分区扫描查询在 `data/stage5_queries/`。建表脚本从 `date_dim` 复制两年日期到独立实验模式。PostgreSQL 17 上，`scan:p=cpu` 或 `scan:p=gpu` 可按 SQL 中的父表别名指派扫描。验收检查所有可见分支的设备，并要求至少一个分支实际执行。执行记录保留叶分区的物理别名和 `partition_parent_alias`。

## JOB

`data/job_queries/` 按原始查询的数字组号和字母变体排序，编号为 `job-001.sql` 至 `job-113.sql`。`query_ids.tsv` 记录原始文件名。执行时向 `--query-id` 传入数字编号，以匹配 `configs/splits.json` 中已有的划分。

本机 `job` 库已导入 2013 年 5 月的 IMDb 快照，以原查询包的 `schema.sql` 建立 21 张表和主键。[原始数据和查询下载页](https://event.cwi.nl/da/job/)

```bash
stamp=$(date +%Y%m%d-%H%M%S)
~/venvs/ggqo/bin/python -m ggqo --bench job --query-id 014 \
  --sql-file data/job_queries/job-014.sql --mode cpu --reps 1 \
  --out "results_local/smoke/job-014-cpu-$stamp.jsonl"
```

## 本机标定与测试

```bash
stamp=$(date +%Y%m%d-%H%M%S)
scripts/measure_bandwidth.sh --out "results_local/calibration/bandwidth-$stamp.csv"
~/venvs/ggqo/bin/python scripts/stage6_calibrate.py \
  --out "results_local/calibration/stage6-$stamp"
~/venvs/ggqo/bin/python -m pytest -v tests
```

`make_splits.py` 按查询家族生成实验划分，要求通过 `--out` 指定新文件。JOB 使用 `query_ids.tsv` 的原始组号，同一组的变体进入同一划分。运行时读取 `configs/splits.json`，并把该文件的校验值写入查询记录。

运行记录 `ggqo.record.v2` 同时保存 `requested.target_plan`、`actual.plan` 和 `actual.logical_plan`。目标记录指派的算子，实际记录保留 PostgreSQL 原始计划和可比较的逻辑算子。批量结果中的 `pair.id` 关联同一条查询同一轮的三种配置，`pair.position` 记录执行顺序。`unwarmed` 表示跳过预热，不能据此判断系统缓存状态。

`actual.nodes` 按物理节点记录启动时间、总时间、循环次数和可用的 worker 明细。耗时来自 `EXPLAIN ANALYZE`，以毫秒记录每循环均值，包含下层开销。零循环节点没有执行。融合算子共用 `actual.logical_plan.fusion_groups` 指向的一个物理节点计时。选择独立 GPU 扫描计时时，可关闭 `pg_strom.enable_gpupreagg` 并指定 CPU 聚合。GPU 连接内合并的扫描和连接按融合节点采集。

节点保留 `Scan-Engine`、`GPU-Cache`、`GPU Pinned Buffer`、连接共享缓冲大小和 CPU 外侧序列化量。传输量、托管内存迁移及执行区间重叠需要单独的采集证据。`Append` 和 `Merge Append` 保留分支结构。GPU 节点输入缺失时在 `actual.logical_plan.unmapped` 给出对应的物理节点。

新版宿主为实际执行的 GPU 节点提供 `gpu_scan_counters`、`gpu_cache_counters` 和 `gpu_pinned_counters`。实际 GPU Direct 读取以正的 `GPU Direct Read Blocks` 计数为准。缓存计数记录每个扫描来源的缓存容量、设备掩码和已处理源行。Pinned 计数保存使用和分配的精确字节数。缓存实测的建表和查询分别在 `data/stage5_queries/residency-cache-data.sql` 与 `data/stage5_queries/residency-cache-scan.sql`。

单卡 Pinned 多趟执行的探测侧 GPU 连接节点另有 `gpu_pinned_probe_counters`，记录成功完成的外表任务数、分区探测次数和从主机装载到暂存区的精确字节数。按其中的 `GPU Plan ID` 可以核对同次执行的 GPU 服务日志。`data/stage5_queries/pinned-multipass.sql` 沿用阶段 4 的 70 万构建行诊断数据。

GPU 查询缓冲区编号在每次执行或重扫时更新。同一轮并行扫描的 worker 从共享状态取用同一个编号。这个编号也用于定位实测计划对应的 GPU 服务记录。

单查询命令可附加 `--gpu-memory-interval-ms 20`，通过 `nvidia-smi` 采样本机整卡显存。`resources.gpu_memory` 按设备 UUID 保存基线、窗口内样本、采样峰值及其与基线的差值，单位为 MiB。启用预热时，基线在预热后测量。窗口覆盖实测 `EXPLAIN ANALYZE` 的客户端调用，结果摘要在采样结束后读取。整卡读数包括设备上的其他活动。样本缺失时保留采样状态及空峰值。

独占查询的 Nsight CUDA 轨迹可用 `python -m ggqo.transfer_trace` 导入。通过 `--trace` 指定 SQLite 导出，用 `--record` 和 `--record-line` 选择运行记录，并给出同次采集的 `--gpu-service-pid` 与新 `--out` 路径。导入器使用实测 EXPLAIN 的时间戳，把显式复制和托管内存迁移按方向写入 `resources.gpu_transfer_trace`。活动时间按事件区间并集计算。传输汇总覆盖同一服务进程在窗口内的主机与设备流量，其中也包括基表扫描读取。

`within_query_cuda_overlap` 按设备保存独占查询中的内核重叠和内核与主机传输的重叠。`--concurrent-copies 2` 则用两个独立会话同时执行同一查询，`--reps` 表示并发组次数。并发组关闭预热，成员一起开始实测 EXPLAIN，等本组全部实测窗口结束后再核对结果。`resources.query_concurrency` 保存组 ID、成员编号、客户端窗口重叠时间及峰值活跃窗口数。并发组里的每查询 CUDA 归因需要额外的查询级 GPU 标识。

## 原生等价代价适配

宿主补丁提供 `pg_strom.cost_adapter=off|native`，默认为 `off`。单查询命令可用 `--guc pg_strom.cost_adapter=native` 启用。`native` 将原生四段代价与候选路径的 `startup_cost`、`total_cost` 同步写入。两项公开代价须与原生值精确相等，校验失败时保留原生值。使用 `SET pg_strom.cost_adapter_audit=on` 可在 `psql` 中查看精确到浮点往返精度的候选代价、候选保留或替换结果，以及上游查找命中的路径。

| 算子 | 公开启动代价 | 公开总代价 |
| --- | --- | --- |
| 扫描 | 启动 | 启动 + 运行 + 结束 |
| 连接 | 启动 + 内侧准备 | 启动 + 内侧准备 + 运行 + 结束 |
| 预聚合 | 启动 | 启动 + 运行 + 结束 |

上游连接和预聚合按原生规则复用串行或并行路径。复用排名使用内部启动、内侧准备与运行三段之和。预聚合把这三段折入自身启动代价。连接和预聚合融合后，由当前候选负责最终输出及回传。

代价接口接收算子类型和原生基数。扫描输入是估计读入元组数，连接输入分别取外侧与内侧路径的估计行数，预聚合输入取其扫描或连接来源的估计行数。输出取当前候选的 `Path.rows`，并传递原生并行除数，供后续模型识别各算子的行数口径。

后续模型若重估整个候选子树，应替换该候选四段累计值。增量估计只加入父节点新增的工作。共享传输在实际设备边界计一次。并发干扰等非可加成本在覆盖相关算子的共同候选内估计，并纳入该候选的累计值。

## 放置基线先导

TPC-H Q12 的强解耦先从纯 CPU 计划确定哈希连接方向和构建侧，再枚举同一结构下的 CPU、GPU 放置。小子图实测参照额外枚举反向连接和适用的 Pinned 阈值。候选须核对实际设备、连接方向、构建侧、Pinned 分配字节和结果摘要。尽可能全 GPU 按可执行候选的 GPU 算子数选取。阶段 4 的全局调优配置在本轮用于对照。

输入驻留启发式使用表级 GPU-Cache 快照。缓存启用且完整输入可用时，将扫描和可融合的预聚合放到 GPU，其余情况选择 CPU。粒度为整表与逻辑算子。[Mordred 的分段放置策略](https://www.vldb.org/pvldb/vol15/p2491-yogatama.pdf)

[Q12 物化边界查询](data/stage5_queries/adaptive-q12.sql) 在同一事务内先物化一次过滤结果，再根据真实行数选择后续哈希连接设备。`psql` 执行时用 `-v` 设置 `window` 和 `threshold`。已核验 `window=1 month`、`window=1 year` 与 `threshold=10000`。阈值用于覆盖两条执行分支。该变体使用 PostgreSQL 临时表和固定阈值。论文中的方法在物理计划内划分执行岛，并用在线估计逐岛放置。[Karnagel 等，PVLDB 2017](https://www.vldb.org/pvldb/vol10/p733-karnagel.pdf)

## 阶段 5 基线协议

冻结交接固定了阶段 7 原生竞争的 44 条查询，以及阶段 9 和阶段 11 强制注入主比较的 29 条查询。名单、覆盖率、宿主版本和原始计数随 `stage5-freeze-20261130` 一并归档。[阶段 5 交接表](docs/阶段5交接表.md) · [固定评估清单](configs/stage5_evaluation.json)

原生调参使用开发集 TPC-H Q1、Q6、Q12，TPC-DS Q3 和 JOB 014。每条查询比较四档设置各三次，每档先预热一次。取规划与执行耗时之和的中位数，相对 `default-2` 归一化后跨查询取几何均值。五条查询的结果摘要与纯 CPU 参考一致才可参与全局选择。60 次正式计时选出 `prefer_gpu-0`。[调参协议](configs/stage5_baselines.yaml) · [全局配置](configs/stage5_native.json)

| 基线 | 本机预演规则 |
| --- | --- |
| 纯 CPU | 关闭 PG-Strom，以实测结果摘要为参考 |
| 调优原生 | 全部查询复用同一套全局 GUC |
| 固定放置 | 按预先指定的事实表分配扫描设备，连接与聚合走 CPU |
| 尽可能全 GPU | 沿用候选树的连接算法和方向，在可执行菜单内按实际 GPU 逻辑算子数量选取 |
| 强解耦 | 固定纯 CPU 计划的逻辑树、连接算法与方向，保留嵌套循环内侧的 CPU 索引扫描。在其余扫描、哈希连接和输入可融合的预聚合中试 GPU，按耗时选取 |
| 输入驻留启发式 | 常规会话关闭 GPU-Cache，表输入在主机，复用纯 CPU 结果。缓存表的开关对照单独记录 |
| 小子图与运行时放置 | 按上文 Q12 的有限候选域和日期参数分别报告 |

静态清单覆盖整个冻结划分。每条查询保存主 SQL 路径与文件摘要。TPC-DS Q12 使用 `query12.sql`。设备指派候选须为平坦查询块，表别名清楚，多表输入须由等值内连接连通。复杂只读查询仍纳入纯 CPU 与调优原生预演。留出查询依据同样规则清点，实机执行留到阶段 11。

预演逐条覆盖开发集和验证集。每个适用配置计时一次，每条 SQL 的超时为 30 秒。保留失败的目标请求和实际执行状态。原生失败或严格指派的菜单找不到任何 GPU 候选时，在有 CPU 参考的情况下尝试一次纯 CPU 恢复。候选与恢复各自记账。

新版预演先用同一会话设置运行普通 `EXPLAIN`，核对设备、连接方向、算法和计划 worker 数。预检细节写入 `placement-preflight.jsonl`。规划失败和不符的候选保留在汇总的提议数中。遇到规划输出缺少分区父别名或算子映射时，交给实际运行校验。实际通过仍要求相同结果、目标节点实际执行、worker 启动数正确及零回退。

`pg_strom.device_map_hard_prune=on` 用于阶段 5 的目标计划采集。PG-Strom 在候选生成后筛选常规路径与部分并行路径。没有可用候选时保留原路径并报告 `HARD_PRUNE_EMPTY_FALLBACK`，最终计划仍须通过指派校验。明确要求 CPU 嵌套循环以普通 GPU 扫描为内侧时，限定连接搜索可以物化扫描结果供重扫复用。该开关默认关闭，原生枚举和代价适配可按原设置运行。

`ggqo.baselines audit` 读取 `--frozen-records`，使用普通 `EXPLAIN` 记录候选列表、拦截原因和五个独立维度。`ggqo.baselines strict-replay` 读取同一指派文件及 `--cpu-records`。`--level` 从 1 到 4 依次启用有向树、算法、设备和并行度。传入 `--audit-from` 时，已证实的宿主能力限制进入 `exclusions.jsonl`，其余指派保留在验收分母。`capability-mask.json` 可与 SQL 的 SHA-256 一起传给阶段 8 的 `QueryGraph`，用于限制当前宿主的 GPU 预聚合选项。

`ggqo.baselines acceptance` 用 `--frozen-records` 和 `--replay-from` 生成冻结总账。`--overlay` 可重复传入定点复验目录。`--storage-evidence` 读取临时表的内联失败和目标计划证据。总账分别保存 `plan_match`、`result_match` 和 `exec_status`，并逐条标注静态排除和规划边界。阶段 8 的 `QueryGraph` 可按完整目标、宿主模块、数据版本和会话设置查询冻结边界。

`stage6-labels.jsonl` 保存查询级实测与右删失耗时。30 秒超时样本只提供耗时下限。短路样本保留整查询耗时，逐算子记录跳过零循环节点。阶段 5 的汇总同时报告严格完整执行率和规划匹配率，逐查询报告达到 80% 阈值的范围。

遇到数据库连接中断时，记录当前请求并等待 PostgreSQL 和 GPU 规划就绪。`rehearse --retry-from` 读取原预演目录，重跑因数据库仍处于恢复窗口而未执行的查询。恢复复用原协议、设备指派菜单版本、原生配置及 SQL 摘要，写入新目录。

JOB 查询遇到压缩或外置文本时，可使用 `default-2` 的原生代价和并行设置，显式设置 `pg_strom.cpu_fallback=on`。21 条开发与验证查询均执行了 GPU 节点，结果与纯 CPU 参考一致。`Fallback-stats` 按物理节点及连接深度记录回退处理次数。兼容配置及实机结果见 [复测汇总](results_local/acceptance/stage5-text-recovery-20261130-153925.5ZpMZJ8O/summary.json)。

需要零回退时，可用 `--device-map` 将报错的文本输入扫描指定到 CPU，并保留查询中已验证可执行的 GPU 扫描。在 `default-2` 代价下，21 条 JOB 查询都用此办法通过结果核对，且每条均实际执行 GPU 扫描。逐条指派与 GUC 见 [阶段 5 同口径重放及文本方案](results_local/acceptance/stage5-ordered-join-20261130-164823.GjOBnS4b/summary.json)。

覆盖模块使用 `baselines` 实验依赖。以下两条命令分别生成静态清单和预演记录。

```bash
stamp=$(date +%Y%m%d-%H%M%S)
~/venvs/ggqo/bin/python -m ggqo.baselines inventory \
  --out "results_local/stage5-coverage-$stamp"
~/venvs/ggqo/bin/python -m ggqo.baselines rehearse \
  --selection configs/stage5_native.json \
  --out "results_local/stage5-rehearsal-$stamp"
```

## 阶段 6 与阶段 7：异构代价模型与宿主原生接入

阶段 6 完成本机六类微基准标定（`scripts/stage6_calibrate.py`），固化硬件参数 `configs/hardware_config.json`、目录统计 `configs/catalog_stats.json` 与灰盒残差权重 `configs/stage6_residual.pt`，核心模型位于 `src/ggqo/costmodel.py`。[阶段 6 交接表](docs/阶段6交接表.md) · [代价模型方案](docs/代价模型方案.md)

阶段 7 在不修改阶段 5 冻结补丁的前提下新增增量补丁 [PG-Strom 6.2 阶段 7 代价适配补丁](patches/pg-strom-6.2-stage7-cost-model.patch)，将 `pg_strom.cost_adapter` 扩展至 `off | native | model` 并通过 `pg_strom.cost_model_config` 动态加载 `configs/hardware_config.json`。[阶段 7 交接表](docs/阶段7交接表.md)

```bash
stamp=$(date +%Y%m%d-%H%M%S)
# 阶段 6 评估与梯度体检
~/venvs/ggqo/bin/python scripts/stage6_eval_costmodel.py --phase all \
  --out "results_local/stage6/eval-$stamp"
# 阶段 7 适配层验收、44 条原生竞争与 §4.9 并行度标定
~/venvs/ggqo/bin/python scripts/stage7_verify_adapter.py \
  --out "results_local/stage7/adapter-verify-$stamp"
~/venvs/ggqo/bin/python scripts/stage7_eval_native.py --reps 3 --timeout-s 30 \
  --out "results_local/stage7/native-competition-$stamp"
~/venvs/ggqo/bin/python scripts/stage7_eval_parallel.py \
  --native-dir "results_local/stage7/native-competition-$stamp" \
  --out "results_local/stage7/parallel-decision-$stamp"
```

## 阶段 8：联合连续表示、可微基数估计器与同估计器原生对照

阶段 8 升级了 `src/ggqo/representation.py`（SQL 查询图、等价类传递闭包、合法二叉连接计划编解码、PyTorch `ContinuousPlanState` 与 Kirchhoff 矩阵–树边缘概率）与 `src/ggqo/estimator.py`（物理外键锚点 + MLP 修正的 `DiffCardinalityEstimator` 与全链路梯度桥接），冻结模型 `configs/stage8_cardinality.pt` 与单表缓存 `configs/stage8_base_scans.json`；并在阶段 7 补丁之上新增增量补丁 [PG-Strom 6.2 阶段 8 基数注入补丁](patches/pg-strom-6.2-stage8-card-inject.patch)（默认关闭的 `pg_strom.card_estimates` GUC），完成同代价模型下的原生规划器基数对照。[阶段 8 交接表](docs/阶段8交接表.md)

```bash
stamp=$(date +%Y%m%d-%H%M%S)
~/venvs/ggqo/bin/python scripts/stage8_train_estimator.py \
  --out "results_local/stage8/cardinality-eval-$stamp"
~/venvs/ggqo/bin/python scripts/stage8_verify_gradients.py \
  --out "results_local/stage8/grad-verify-$stamp"
~/venvs/ggqo/bin/python scripts/stage8_eval_native_card.py --reps 3 --timeout-s 30 \
  --out "results_local/stage8/native-card-control-$stamp"
```

## 阶段 9：联合搜索、离散化与实机注入

阶段 9 在 `src/ggqo/search.py` 实现连续多起点松弛 + 退火解码 + 耦合邻域离散局部精化搜索器 `JointPlanSearcher`、强解耦对照 `StrongDecoupledSearcher`、小子图穷举参照 `ExhaustiveSubgraphReference` 与宿主预检注入器 `PlanInjector`，配套只读索引目录 `configs/stage9_index_catalog.json` 并完成全链路无损提速（冻结预算 `restarts=4, steps_per_restart=35, local_refine_max_steps=30, seed=42`）。[阶段 9 交接表](docs/阶段9交接表.md)

```bash
stamp=$(date +%Y%m%d-%H%M%S)
~/venvs/ggqo/bin/python scripts/stage9_verify_steps.py \
  --out "results_local/stage9/step-verify-$stamp"
~/venvs/ggqo/bin/python scripts/stage9_eval_joint.py --reps 3 --timeout-s 30 \
  --out "results_local/stage9/joint-eval-$stamp"
```

## 阶段 10：方向保真训练与四目标对照

阶段 10 新增 `src/ggqo/direction.py`，在严格锁定 `dev` 划分、冻结代价模型与阶段 9 搜索器/预算的前提下，完成非凸双井分离实验与 $\alpha$-敏感性检验、固定预算配对交错（RCBD）参考方向采集、四类训练目标（`q_error` / `cost_value` / `naive_decision` / `direction_fidelity`）同预算对比与 29 条开发/验证端到端评测，冻结方向保真权重 `configs/stage10_direction_cardinality.pt`。[阶段 10 交接表](docs/阶段10交接表.md)

```bash
stamp=$(date +%Y%m%d-%H%M%S)
~/venvs/ggqo/bin/python scripts/stage10_separation_exp.py \
  --out "results_local/stage10/separation-$stamp"
~/venvs/ggqo/bin/python scripts/stage10_collect_directions.py \
  --workers 2,0 --max-perts-primary 6 --max-perts-secondary 3 --reps 3 --timeout-s 10 \
  --out "results_local/stage10/dev-directions-$stamp"
~/venvs/ggqo/bin/python scripts/stage10_train_compare.py \
  --directions-dir "results_local/stage10/dev-directions-$stamp" \
  --out "results_local/stage10/train-compare-$stamp"
~/venvs/ggqo/bin/python scripts/stage10_eval_e2e.py \
  --train-dir "results_local/stage10/train-compare-$stamp" \
  --out "results_local/stage10/e2e-eval-$stamp"
```

## 阶段 11：43 条正式盲测、六大消融与稳健性评估

阶段 11 在冻结全部前置模型、宿主补丁与搜索预算的前提下，一次性解封从未接触的 43 条正式测试集 `test`（20 TPC-DS + 23 JOB），完成覆盖清点与统计功效复算、双轨制四级归因端到端实机评测、六大核心模块消融（峰值显存与多趟、数据—设备对偶、多会话真实并发 `N=1,2,4,8`、融合计费、纯白盒 vs 灰盒残差、五类训练目标盲测）及稳健性灵敏度验证。[阶段 11 交接表](docs/阶段11交接表.md)

```bash
stamp=$(date +%Y%m%d-%H%M%S)
~/venvs/ggqo/bin/python scripts/stage11_test_coverage.py \
  --out "results_local/stage11/test-coverage-$stamp"
~/venvs/ggqo/bin/python scripts/stage11_eval_test_main.py \
  --coverage-dir "results_local/stage11/test-coverage-$stamp" \
  --out "results_local/stage11/test-main-$stamp"
~/venvs/ggqo/bin/python scripts/stage11_ablations.py \
  --coverage-dir "results_local/stage11/test-coverage-$stamp" \
  --main-dir "results_local/stage11/test-main-$stamp" \
  --out "results_local/stage11/ablations-$stamp"
~/venvs/ggqo/bin/python scripts/stage11_robustness.py \
  --coverage-dir "results_local/stage11/test-coverage-$stamp" \
  --main-dir "results_local/stage11/test-main-$stamp" \
  --out "results_local/stage11/robustness-$stamp"
```
