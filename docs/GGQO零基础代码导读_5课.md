# GGQO 零基础代码导读（共 5 课）

> **写给零基础读者的话**：这份手册不预设你懂数据库内核、PyTorch 或查询优化。所有专业词第一次出现都会用大白话解释，**每一段贴出的代码都直接摘自本仓库真实源文件**，附带“逐行白话翻译”和文件行号，照着读完这 5 课，你就能看懂 GGQO 从输入一条 SQL 到真机 CPU+GPU 跑出结果的完整代码实现。

---

## 课前 2 分钟：全书地图 + PyTorch 极简预备知识

### 1. 一共有 5 课，分别对应哪几个文件？

| 课程 | 角色比喻 | 核心源码文件 | 本课你要彻底搞懂的问题 |
| :--- | :--- | :--- | :--- |
| **第 1 课** | 翻译官 | `src/ggqo/representation.py` | SQL 怎么变成“图”？离散的选择怎么变成可滑动的“连续旋钮”？ |
| **第 2 课** | 会计师 | `src/ggqo/costmodel.py` | 给定一个计划，代码怎么算出毫秒数（传输、融合、显存、并发、残差）？ |
| **第 3 课** | 估量员 | `src/ggqo/estimator.py` | 小神经网络怎么猜拼表后的行数？梯度怎么从“毫秒”穿过它回到“旋钮”？ |
| **第 4 课** | 总导演 + 真机厨房 | `src/ggqo/search.py` + `patches/*.patch` | 搜索循环怎么跑？搜完的方案怎么发给改过内核的 PostgreSQL 真机跑？ |
| **第 5 课** | 特训教练 + 闭卷考官 | `src/ggqo/direction.py` + `scripts/stage11_*.py` | 方向保真训练怎么对齐梯度方向？43 条盲测怎么防作弊并出最终数据？ |

### 2. 一条 SQL 走完 GGQO 的全流程

```text
  原始 SQL（如 tpch-12.sql）
     │
     ▼ [第 1 课 representation.py] 解析成“表与连线”的图 (QueryGraph) + 造出一排连续旋钮 (ContinuousPlanState)
     ▼ [第 3 课 estimator.py]      递归预测每种拼法会产生多少行 (DiffCardinalityEstimator, 2,049 参数)
     ▼ [第 2 课 costmodel.py]      按本机硬件速度算出预计毫秒数 (GreyBoxHeteroCostModel, 白盒 + 513 参数)
     ▼ [第 4 课 search.py]         反复“算毫秒 → 反向求导 → 拧旋钮”35 步，解码成合法计划 + 局部微调
     ▼ [第 4 课 patches/*.patch]   转成指令发给改过内核的 PostgreSQL + PG-Strom，在 RTX 5060 Ti 真机跑出结果
     │
     └──（离线训练阶段）[第 5 课 direction.py] 在开发集真机测相邻计划的真实快慢斜率，特训第 3 课的估量员
```

### 3. 看懂代码只需先记 3 个 PyTorch 极简概念
- **`Tensor`（张量）**：你就把它当成“会记住计算过程的数字/数组”。
- **`nn.Parameter`（可调旋钮）**：一种特殊的 `Tensor`，告诉 PyTorch：“优化时请你自动修改这个数”。
- **`loss.backward()`（自动求导）**：PyTorch 顺着算式往回推，算出每个旋钮的**梯度（`.grad`）**——梯度是正的，说明“旋钮往大拧会让耗时变长”，优化器（`Adam`）就会自动把旋钮往小拧；反之往大拧。

---

## 第 1 课：翻译官 `representation.py` —— 把 SQL 变成“图”和“连续旋钮”

**核心文件**：`src/ggqo/representation.py`

### 1.1 第一步：SQL 怎么变成程序里的对象？（`QueryGraph`）

电脑看不懂英文 SQL，第一步必须把 SQL 拆成结构化的**查询图（`QueryGraph`，第 92–175 行）**。

举个最简单的例子（两表连接 `tpch:12`）：`orders`（订单表）和 `lineitem`（订单明细表）按 `o_orderkey = l_orderkey` 拼在一起。翻译官调用 `build_query_graph_from_sql(...)`（第 509 行，底层用 `sqlglot` 解析 SQL 语法树）后，得到一个 `QueryGraph` 对象：

```python
# src/ggqo/representation.py (第 92-120 行，节选核心字段)
class QueryGraph:
    relations: list[str]                    # 所有表的别名，例如 ["orders", "lineitem"]
    predicates: dict[tuple[int, int], str]  # 哪两张表之间有连接条件，例如 {(0, 1): "o_orderkey = l_orderkey"}
    rows: dict[str, int | float]            # 每张表过滤完大概多少行（来自单表估算）
    widths: dict[str, float]                # 每行大概占多少字节（用来算传输字节数）
    edge_key_info: dict[tuple[int, int], list[dict]]  # 连接键的唯一值个数 NDV、空值率（给第 3 课估量员用）
    indexed_columns: dict[str, frozenset[str]]        # 哪些列建了索引（判断能不能走高速索引嵌套循环）
    gpu_preaggregation_allowed: bool        # 这条 SQL 允不允许做 GPU 预聚合（读自能力掩码）
    cpu_only_aliases: frozenset[str]        # 哪些表只能留 CPU（如含 TOAST 长文本的 movie_info！）
```

**最关键的安全设计（防崩溃的秘密在这里！）**：
在 `QueryGraph.__post_init__`（第 144–165 行）里，代码自动检查两件事：
1. 表名如果在 `DEFAULT_TOAST_CPU_TABLES`（如 IMDb 的 `movie_info`）里，直接把它的别名加入 `cpu_only_aliases`；
2. 用 SQL 文本的 SHA-256 指纹去查阶段 5 冻结的 `capability-mask.json`，若该查询不支持 GPU 预聚合，就把 `gpu_preaggregation_allowed` 设为 `False`。

> **零基础记住这一点**：原生 PG-Strom 之所以在盲测里 8 条 JOB 直接崩溃，是因为它不懂提前避开长文本表；GGQO 在“第 1 棒”读完 SQL 就直接给危险表贴了禁 GPU 封条！

---

### 1.2 第二步：什么是“离散计划”？（`DiscretePlan`）

数据库最后要执行的，是一棵清清楚楚的**二叉树（`DiscretePlan`，第 755 行）**：
- **叶子节点**：每张基表怎么扫（走 CPU 还是 GPU？有没有用 GPU 显存缓存？）；
- **内部节点**：哪两棵子树拼在一起（谁是外表探测侧、谁是内表构建侧？用 `hash` / `merge` / `nestloop` 哪个算法？在 CPU 拼还是 GPU 拼？要不要和下层算子融合？）；
- **整棵树顶层**：开几个并行进程（`workers = 0` 或 `2`）？最终聚合在 CPU 还是 GPU？

**难题来了**：二叉树、CPU/GPU、选哪种算法全是**离散的“非 0 即 1”选择**，没法求导，怎么办？

---

### 1.3 第三步：把离散选择变成 7 组可求导的“连续旋钮”（`ContinuousPlanState`）

看真实代码（`src/ggqo/representation.py` 第 1652–1701 行），它把整个异构执行计划全部编码成了一排 PyTorch `nn.Parameter`：

```python
# src/ggqo/representation.py (第 1677-1698 行)
class ContinuousPlanState(nn.Module):
    def __init__(self, graph: QueryGraph, ...):
        # 7 组可拧动的连续旋钮（初始全在 0 左右，经 sigmoid/softmax 后变成 0~1 概率）
        self.edge_logits           = nn.Parameter(torch.zeros((self.m,)))       # ① 连接边打分：决定先拼哪两张表
        self.scan_device_logits    = nn.Parameter(torch.zeros((self.n,)))       # ② 每张表扫 CPU(0) 还是 GPU(1)
        self.join_device_logits    = nn.Parameter(torch.zeros((self.n_joins,))) # ③ 每次连接放 CPU(0) 还是 GPU(1)
        self.join_algo_gpu_logits  = nn.Parameter(torch.zeros((self.n_joins, 2))) # ④a GPU 算法分布
        self.join_algo_cpu_logits  = nn.Parameter(torch.zeros((self.n_joins, 3))) # ④b CPU 算法分布(hash/merge/nl)
        self.join_direction_logits = nn.Parameter(torch.zeros((self.n_joins,))) # ⑤ 谁当构建侧、谁当探测侧
        self.residency_logits      = nn.Parameter(torch.full((self.n,), -2.0))  # ⑥ 表是否常驻 GPU Cache
        self.fusion_logits         = nn.Parameter(torch.full((self.n_joins,), 2.0)) # ⑦ 是否与下层 GPU 算子融合
        self.preagg_device_logit   = nn.Parameter(torch.zeros(()))              # 顶层预聚合设备
        self.parallel_logits       = nn.Parameter(torch.zeros((len(WORKER_CHOICES),))) # 并行度

        # 硬掩码（Buffer：锁死不可拧，确保梯度永远不会把非法选择拧出来！）
        self.register_buffer("scan_gpu_mask", ...)      # TOAST 表这里直接是 0.0
        self.register_buffer("gpu_algo_mask", torch.tensor([1.0, 0.0])) # 开源版 GPU 只允许 hash
```

### 1.4 本课最精妙的两行代码：如何既保证“树合法无环”，又能“算梯度”？

请看 `ContinuousPlanState.relaxed()`（第 1785–1821 行）：

```python
# 1. 用 Kirchhoff 矩阵-树定理，把连续边打分精确转成“每条边落在合法生成树里的概率”
edge_probs = spanning_tree_edge_marginals(self.n, self.edges, self.edge_logits, temperature=tau, ...)

# 2. 用 Kruskal 算法挑出一棵 100% 合法、无环的 0/1 离散生成树 hard_mask
tree_edges, hard_mask = self._hard_tree_edge_mask(temperature=tau, sample=sample, rng=rng)

# 3. Straight-Through（直通）魔法：
#    前向算数值时：(edge_probs - edge_probs.detach()) 等于 0，所以结果就是精确的 0/1 树 hard_mask！
#    反向求导时：hard_mask 和 detach() 导数都是 0，所以梯度原封不动流向 edge_probs → edge_logits！
st_edge_mask = hard_mask + (edge_probs - edge_probs.detach())

# 4. 设备概率乘以硬掩码：TOAST 表 scan_gpu_mask=0，不管怎么拧，scan_q 永远是 0（稳留 CPU）！
scan_q = torch.sigmoid(self.scan_device_logits / tau) * self.scan_gpu_mask

# 5. 设备门控算法混合：GPU 上没有 merge join，所以 p_merge 只乘在 (1 - join_q) 即 CPU 概率上！
p_hash  = q_col * algo_gpu_probs[:, 0:1] + (1.0 - q_col) * algo_cpu_probs[:, 0:1]
p_merge = (1.0 - q_col) * algo_cpu_probs[:, 1:2]
p_nest  = q_col * algo_gpu_probs[:, 1:2] + (1.0 - q_col) * algo_cpu_probs[:, 2:3]
```

> **第 1 课通关小结**：`representation.py` 干了三件事——① 把 SQL 变 `QueryGraph` 并贴上防崩溃掩码；② 用 `ContinuousPlanState` 把全部离散决策做成旋钮；③ 用 **Kirchhoff 矩阵–树 + Straight-Through** 让前向恒为合法无环树、反向照样能传梯度。

---

## 第 2 课：会计师 `costmodel.py` —— 异构代价怎么一步步算出毫秒数？

**核心文件**：`src/ggqo/costmodel.py`（核心类 `GreyBoxHeteroCostModel`，第 453 行）  
**配套配置**：`configs/hardware_config.json`（本机实测硬件速度表）、`configs/stage6_residual.pt`（513 参数残差权重）

### 2.1 为什么要做成“灰盒”而不是纯黑盒神经网络？

- **纯黑盒神经网络**：需要几万条真机训练数据，换一张显卡就废了，而且外推到没见过的超大表容易胡说八道。
- **GGQO 灰盒 = 物理白盒骨架（五大积木）+ 极轻量残差微调网（仅 513 个参数）**：
  - 物理公式已经能解释绝大部分真实耗时（H2D 14.04 GB/s、GPU 扫描 5.68 GB/s、显存 8 GB 上限等全是从你本机实测标定进 `hardware_config.json` 的）；
  - 残差网只负责补齐物理公式漏掉的细微系统开销，且幅度被 **`0.3 * tanh(...)` 死锁在 `[-30%, +30%]` 内**，绝不会瞎预测！

```python
# src/ggqo/costmodel.py (第 478-484 行)
# 2 层极轻量化残差 MLP：14 维整计划特征 -> 32 -> 1（总共 513 个可训练参数）
self.residual_mlp = nn.Sequential(
    nn.Linear(self.plan_feat_dim, 32),
    nn.SiLU(),
    nn.Linear(32, 1),
)
# 末层严格零初始化：训练第 0 步时残差精确等于 0，起点就是纯物理白盒！
nn.init.zeros_(self.residual_mlp[-1].weight)
nn.init.zeros_(self.residual_mlp[-1].bias)
```

### 2.2 物理白盒的“五大积木”（每一块都可求导！）

在 `GreyBoxHeteroCostModel` 里，总耗时由 5 个物理积木拼装而成：

1. **积木 1：单算子屋顶线 + 四段 GPU 计费（`gpu_cost_segments`，第 529–605 行）**
   - 任何算子耗时都是 **“算力瓶颈”和“内存带宽瓶颈”取较大者**（Roofline 屋顶线模型）。
   - 但普通 `max(a, b)` 在拐点不可导，代码用代数平滑最大值 `smooth_max`（第 494 行）：
     ```python
     # 永远平滑、量纲一致、绝不溢出
     0.5 * (a + b + torch.sqrt((a - b) ** 2 + eps ** 2))
     ```
   - GPU 算子精确拆成和 PG-Strom 源码一模一样的 **4 段**：`startup`（内核启动，~1.97 ms）+ `inner`（内表哈希构建）+ `run`（主扫描/探测）+ `final`（结果从 GPU 传回 CPU 的 PCIe + KDS 解包耗时）。
   - 如果一张表在 GPU 缓存里命中（`cache_hit=1`），运行时间立刻乘以本机实测折扣 `cache_factor = 0.0177`（快 ~56 倍！）。

2. **积木 2：跨设备 PCIe 传输（`smooth_switch`，第 501 行）**
   - 只有当子算子和父算子**不在同一个设备**（一个 CPU、一个 GPU）时才要付 PCIe 运费！
   - 连续优化里设备是 0~1 的概率 `q_u, q_v`，代码用归零切换函数 `smooth_switch(q_u, q_v)`：当 `q_u == q_v`（同设备）时**精确等于 0**；当 `|q_u - q_v| == 1`（跨设备）时**精确等于 1**，再乘以 `bytes / BW_pcie`。

3. **积木 3：算子融合去重（`fused_into_parent` / `fused_with_child`，第 577 & 592 行）**
   - PG-Strom 会把相邻的 `GpuScan + GpuJoin + GpuPreAgg` 合并成一个 GPU 大内核。
   - 代码里只要融合标志为 1，下层算子的 `final`（回传 CPU 费）乘 `(1 - f_up)` 归零，上层算子的 `startup` 乘 `(1 - f_dn)` 归零——彻底避免重复计费！

4. **积木 4：路径相关峰值显存 + Pinned 多趟重扫（第 960–1010 行）**
   - **搜索期（软代理）**：用平滑最大值算整条执行时间线上的峰值显存，超限加软障碍；如果开启了 Pinned 内表缓冲，用阶梯 sigmoid 代理刻画“构建表每超过 1,024 MiB 就要切一趟分区、外表多扫一遍”的额外代价。
   - **解码后（硬校验 `verify_discrete_memory`）**：按精确 `ceil(mib / 1024)` 算精准峰值显存和分区数，凡是超过显卡硬上限 `7,906.5 MiB` 或单卡最大分区数的计划，**直接一票否决淘汰**！

5. **积木 5：多会话并发干扰不动点求解器（`concurrency_multiplier` & `solve_concurrency_fixed_point`，第 1014–1060 行）**
   - 现实里多个查询同时抢 GPU 时，每个查询都会变慢，变慢后重叠时间更长，反过来又让彼此更慢（循环依赖）。
   - 代码借鉴 SIGMOD 2021 的 **MB2** 思路：
     ```python
     # 负载未超拐点 rho_knee=1.0 时，ReLU=0，倍率精确为 1.0；超拐点后按二次方加速变慢
     gpu_pen = alpha_gpu * (F.relu(rg - rho_knee_gpu) ** 2)
     return 1.0 + qt * gpu_pen + (1.0 - qt) * cpu_pen
     ```
   - 然后用阻尼不动点迭代求解几步，让各任务的“耗时”与“重叠窗口”收敛稳定——实测在 `N=8` 并发下把预测误差从 `6.74×` 压到 **`1.09×`**！

> **第 2 课通关小结**：`costmodel.py` 把本机 RTX 5060 Ti 和 CPU 的真实物理规律写成了 5 块可求导积木，再加上一个被锁在 ±30% 内的 513 参数残差网，把未见盲测计划的中位误差从原版 PG 的 `96.9%` 压到了 `32.7%`。

---

## 第 3 课：估量员与梯度桥梁 `estimator.py` —— 猜行数 + 串起完整求导链

**核心文件**：`src/ggqo/estimator.py`  
**冻结权重**：`configs/stage8_cardinality.pt`（阶段 8 点误差版） / `configs/stage10_direction_cardinality.pt`（阶段 10 方向保真版），均为 **2,049 参数**。

### 3.1 小神经网络是怎么把基数误差缩小 113 倍的？（`DiffCardinalityEstimator`，第 238–304 行）

直接看它的核心预测代码 `forward_step`（只有十几行！）：

```python
# src/ggqo/estimator.py (第 280-303 行)
def forward_step(self, feats: torch.Tensor, log_indep_anchor: torch.Tensor):
    # 1. 把 25 维特征按训练集均值/方差标准化
    z = ((feats - self.feat_mean) / self.feat_std).clamp(-10.0, 10.0)
    # 2. 通过 2 层 32 维的小 MLP（Linear -> LayerNorm -> SiLU -> Linear -> LayerNorm -> SiLU -> Linear）
    out = self.net(z).squeeze(-1)
    # 3. 限幅对数偏移 delta ∈ [-10, +10]
    delta = self.max_log_shift * torch.tanh(out)
    # 4. 关键公式：物理独立性锚点 + MLP 修正，再还原成行数！
    log_pred = F.softplus(log_indep_anchor + delta, beta=2.0).clamp(max=22.0)
    rows_pred = torch.expm1(log_pred).clamp(min=0.0)
    return log_pred, rows_pred
```

**为什么这么稳？（物理锚点的威力）**：
- 它不是让神经网络空手猜行数，而是先算一个**关系代数物理锚点 `log_indep_anchor`**：
  $$\text{锚点行数} \approx \frac{\text{左子树行数} \times \text{右子树行数}}{\prod_{\text{等价类}} \text{连接键唯一值个数 NDV}}$$
  并且专门按**等价类去重**（比如 `A.id = B.id` 且 `B.id = C.id` 且 `A.id = C.id` 属于同一个等价类，只除一次 `NDV`，防止多对多连接把行数除成 0）。
- 小 MLP 只需要在“已经八九不离十”的物理锚点上做**对数空间微调**，所以只用 2,049 个参数就把验证集误差从 `206×` 压到 **`1.82×`**！

### 3.2 关键桥梁：梯度怎么从“毫秒”一路穿过估计器回到“连接顺序旋钮”？

看 `predict_join_node`（第 305 行）和 `evaluate_continuous_plan`（第 926 行）：
1. 在连续搜索时，每条连接边都有一个来自第 1 课的 Straight-Through 边权重 `st_edge_mask`（前向是 `0` 或 `1`，反向带着 Kirchhoff 概率梯度）；
2. `predict_join_node` 自底向上遍历二叉连接树：每次把左子树和右子树拼起来时，**把跨割连接边的 `st_edge_mask` 乘进了 25 维特征和物理锚点里**；
3. 算出的每层中间行数 `rows_pred` 直接送进第 2 课的 `GreyBoxHeteroCostModel` 算出总耗时 `total_ms`；
4. 所以当你调用 `loss.backward()` 时，PyTorch 自动完成链式求导：
   $$\frac{\partial \hat{T}}{\partial s_e} = \frac{\partial \hat{T}}{\partial \hat{c}} \cdot \frac{\partial \hat{c}}{\partial s_e}$$
   这就是**“改变某条连接边权重 → 中间表行数变化 → GPU 传输与显存代价变化”**的端到端梯度通道！（第 8 阶段专门在 19 条含环图上测试验证过：这条跨估计器梯度 100% 非零且有限。）

### 3.3 为什么文件后面还单独写了一个 `evaluate_discrete_plan`（第 1619 行）？

- 阶段 9 做局部微调时，要在几毫秒内评价几百个**确定的离散邻居计划**，完全不需要 PyTorch 建计算图和求导；
- 所以我们在 `estimator.py` 里把同一套物理公式用**纯 Python 浮点数**重写了一遍（精度与 PyTorch 版对齐到 `< 1e-4 ms`），同时加上“按子集整批预计算基数缓存”和“向量化树拓扑求值”，把搜索速度硬生生提升了 **`4.8×–5.9×`**（单查询中位只要 ~1 秒）！

---

## 第 4 课：总导演 `search.py` + 数据库手术刀 `patches/` —— 搜出方案并真机落地

**核心文件**：`src/ggqo/search.py` + `patches/pg-strom-6.2-*.patch`

### 4.1 联合搜索器的完整工作流程（`JointPlanSearcher.search`，第 474–720 行）

当你调用 `searcher.search(graph)` 时，它会按固定冻结预算（`restarts=4, steps_per_restart=35, local_refine_max_steps=30`）执行 **3 幕戏**：

- **第 1 幕：4 个不同起点同时出发（防掉进局部坏坑）**
  - 起点 0：按两表选择性先验出发；
  - 起点 1：偏深 GPU 盆地出发；
  - 起点 2、3：加随机扰动并在前段开启 **Gumbel-Kruskal 探索**（故意多抖动试探不同连接树结构）。
- **第 2 幕：每个起点跑 35 步“指数退火梯度下降”（第 553–620 行）**
  - 温度 $\tau$ 从 `1.5` 指数降到 `0.25`：刚开始旋钮很软（允许各种设备/算法平滑混合试探），越往后越硬（逐渐逼近非 0 即 1 的明确选择）；
  - 每一步调用 `evaluate_continuous_plan` 算预计毫秒 → `loss = torch.log1p(total_ms)` → `loss.backward()` → L2 梯度裁剪防爆炸 → `Adam` 更新旋钮；
  - 每隔几步就把当前旋钮解码成离散计划，立刻过两关安检：**`validate_discrete_plan`（语法与能力合法）+ `verify_discrete_memory`（硬显存安全）**，合格的收进候选池 `pool`。
- **第 3 幕：耦合邻域离散局部精化（把最后 5% 潜力榨干）**
  - 从候选池挑出结构/设备互异的前几名好计划，各做最多 30 步贪心爬山：尝试单步设备翻转、交换构建侧、连接旋转，以及专门针对 CPU–GPU 耦合的 3 种大步邻域（`idx_nl` 索引嵌套循环、`gpu_spine` 整链上 GPU、`swap_gpu` 翻转 GPU 连接方向），只要纯浮点 `evaluate_discrete_plan` 算出来更快且合法，就立刻采纳！

*(顺便一提：同文件里的 `StrongDecoupledSearcher`（第 776 行）就是把“连接顺序旋钮”锁死在纯 CPU 树上、只放开设备旋钮跑同一套逻辑，用来做公平的“强解耦主对照”。)*

---

### 4.2 搜出来的计划，怎么真正塞进 PostgreSQL 跑？（`PlanInjector` + 3 份 C 补丁）

这是整个项目工程含金量最高的一环——**没有这步，前面全是纸上谈兵！**

1. **安全预检 + 真机执行 + 确定性回退（`PlanInjector`，`search.py` 第 1059–1150 行）**
   - 把最优的 Top-k 候选计划翻译成一串数据库会话指令（GUC），长这样：
     ```sql
     SET pg_strom.enabled = on;
     SET pg_strom.cpu_fallback = off;
     SET pg_strom.device_map = 'scan:orders=gpu;scan:lineitem=gpu;join:lineitem+orders=gpu:hash:build=orders;preagg:lineitem,orders=cpu';
     SET pg_strom.device_map_exact_join_order = on;
     SET pg_strom.device_map_hard_prune = on;
     ```
   - **先轻预检（`preflight_candidates`）**：发一条普通 `EXPLAIN (FORMAT JSON)`（毫秒级，不真正跑数据），检查 PostgreSQL 规划出来的计划树是不是 100% 服从了我们的顺序、算法、设备、构建侧和并行度；如果不服从，自动试候选池里的下一个计划；
   - **再真机实跑（`execute_once`）**：预检通过后跑 `EXPLAIN ANALYZE`，拿到真实执行毫秒数，并执行 `result_digest` 逐行哈希核对结果和纯 CPU 100% 一致；如果全部候选预检都失败或超时，自动安全回退到同估计器原生规划器，绝不让系统挂掉！

2. **3 份 PG-Strom 6.2 C 语言补丁到底改了数据库内核什么？（`patches/`）**
   开源版 PG-Strom 本来听不懂上面那些指令，我们在 C 源码里按阶段打了 3 份增量补丁：
   - **`patches/pg-strom-6.2-device-map.patch`（阶段 5，6,105 行主力补丁）**：给 PG-Strom 装上“精准遥控器”——解析 `pg_strom.device_map`，在规划器生成扫描/连接/预聚合路径时按表别名硬筛设备、强制精确连接顺序和构建侧、支持 CPU 外表喂给 GPU 连接、支持单卡 Pinned 两分区多趟探测并上报精确显存/探测计数；
   - **`patches/pg-strom-6.2-stage7-cost-model.patch`（阶段 7）**：新增 `pg_strom.cost_adapter = off | native | model`，运行时动态读取 `configs/hardware_config.json`，把第 2 课的四段物理代价公式直接搬进 PG-Strom C 规划器内部（和 Python 误差 `< 1e-7`），配置异常时确定性回退原生；
   - **`patches/pg-strom-6.2-stage8-card-inject.patch`（阶段 8）**：新增 `pg_strom.card_estimates` 参数，允许把第 3 课预测出的各子集基数直接覆写进 PostgreSQL 的 `joinrel->rows`，既能给原生规划器提速，也能做公平的“同基数对照”。

---

## 第 5 课：特训教练 `direction.py` + 闭卷盲测 `scripts/stage11_*.py`

**核心文件**：`src/ggqo/direction.py` + `scripts/stage10_*.py` + `scripts/stage11_*.py`

### 5.1 方向保真训练在代码里是怎么跑完的？（`direction.py`）

整个阶段 10 的训练分 3 个脚本接力（**严格加了 `assert_no_test_split` 守卫，一旦代码不小心碰到 `val` 或 `test` 直接报错中止！**）：

1. **真机采坡度标签**（`scripts/stage10_collect_directions.py`）：
   - 只用 17 条多表 `dev` 查询，在搜索锚点周围生成 143 组 `device` / `algo_dir` / `structure` 单步邻居；
   - 每组在真机上随机交错跑 3 轮（465 次真实执行，共 18 分钟），用单侧 UCB 门控筛出 **99 组（69.2%）** 确凿超过测量噪声的“真坡度”，同时把实跑出来的 128 棵计划树真实行数存下来，保证后续 4 个对比目标吃**完全相同的数据**。
2. **四目标同台训练**（`scripts/stage10_train_compare.py` → 调用 `direction.py` 第 805 行 `compute_stage10_objective_loss`）：
   - 固定第 2 课代价模型不动，从同一个阶段 8 权重出发，用同样的 2,049 参数分别训练 4 个版本：`q_error`、`cost_value`、`naive_decision`、`direction_fidelity`；
   - `direction_fidelity` 的核心就在 `_block_direction_loss`（第 790–802 行）：
     ```python
     # 1. 方向余弦损失：预测坡度向量 d_pred 与真机坡度向量 d_true 夹角越小越好
     # 2. 尺度不变幅值损失：坡度陡缓在 log1p 尺度上对齐
     # 3. 边界符号罚项：一旦真机变慢而模型说变快（正负号反了），施加强梯度纠正！
     sign_hinge = F.softplus(-(torch.sign(d_true) * d_pred) / 0.15).mean()
     return cos_loss + lambda_mag * mag_loss + w_sign_hinge * sign_hinge
     ```
   - 噪声模糊的 30.8% 邻居自动回退为 `smooth_l1_loss`，再叠加 `0.25 * qerr_loss` 防报数失真。最终冻结权重写入 `configs/stage10_direction_cardinality.pt`。
3. **验证端到端泛化**（`scripts/stage10_eval_e2e.py`）：在 29 条开发/验证查询上同预算跑 5 组估计器，独立 `val w=0` 上 `direction_fidelity` 10/10 全胜基础估计器（$p=0.00098$）。

---

### 5.2 43 条正式盲测是怎么防作弊、怎么跑完的？（`scripts/stage11_*.py`）

进入阶段 11 后，**`src/ggqo/`、`configs/*.pt`、`patches/` 全部冻结零改动**，4 个脚本一次性解封从未接触的 43 条 `test` 查询：

1. **`scripts/stage11_test_coverage.py`（清点考卷）**：
   - 把 43 条盲测按客观规则分成三层：21 条平坦等值连接可联合注入、14 条带 CTE/窗口/子查询的复杂 TPC-DS 仅参与原生代价竞争、8 条在纯 CPU 30 s 基准下超时或语法报错；
   - 同时建立每条查询的纯 CPU 基准摘要（作正确性标准答案）和单表扫描行数缓存。
2. **`scripts/stage11_eval_test_main.py`（正式闭卷大考）**：
   - 同查询内把所有对比臂（`cpu_0/2`、`prefer_gpu_0`、`native_default_2`、`model_0/2`、`model_estcard`、`strong_decoupled`、`joint_s8`、`joint_s10`、`joint_s10_qerr`）按随机顺序交错执行 3 轮，并内置 `_wait_pg_ready`（原生 PG-Strom 崩溃时等待数据库自动恢复，不连累后面的查询）；
   - 自动按**严格共同跑通子集**计算几何均值、总耗时、中位降幅和单侧 Wilcoxon $p$ 值，避免幸存者偏差，且如实标记预注册门槛是否通过。
3. **`scripts/stage11_ablations.py`（拆部件验真假）**：
   - 跑完六大模块消融：显存与 Pinned 多趟、数据–设备对偶、本机真多会话并发（`N=1,2,4,8`）、算子融合去重、105 条盲测计划纯白盒 vs 灰盒残差、五类训练目标盲测对比。
4. **`scripts/stage11_robustness.py`（压力与分层体检）**：
   - 测 4 档搜索预算曲线（证实冻结 `(4,35,30)` 是执行最优点）、按表数规模/TOAST 分层切片，并拼接全量 49 条跨划分分层补充。

---

## 附：零基础动手验证 3 条命令（随时在终端亲自体验）

如果你想亲眼看代码跑起来，在本机打开终端执行这 3 条只读/安全命令即可（不会修改任何冻结模型）：

```bash
cd /home/terryhsu/文档/GGQO

# 1. 跑一遍全部 57 项单元测试（约 10 秒，涵盖第 1~5 课所有核心函数！）
~/venvs/ggqo/bin/python -m pytest -v tests

# 2. 亲眼看一条两表 SQL (tpch:12) 怎么经过「翻译 → 估量 → 算账 → 联合搜索」输出最优计划
~/venvs/ggqo/bin/python -c '
import json
from pathlib import Path
from ggqo.plan import target_device_map
from ggqo.representation import build_query_graph_from_file
from ggqo.search import JointPlanSearcher, SearchConfig, load_stage9_models
cm, est, _ = load_stage9_models(
    "configs/hardware_config.json",
    "configs/stage6_residual.pt",
    "configs/stage10_direction_cardinality.pt",
)
cat = json.loads(Path("configs/catalog_stats.json").read_text())
cap = json.loads(Path("results/stage5/frozen/capability-mask.json").read_text())
sc = json.loads(Path("configs/stage8_base_scans.json").read_text())["queries"]["tpch:12"]
g = build_query_graph_from_file(
    "data/tpch_queries/tpch-12.sql", bench="tpch", query_id="12",
    catalog_stats=cat, capability_mask=cap,
    scan_rows={a: v["plan_rows"] for a, v in sc.items()},
    scan_widths={a: v["width"] for a, v in sc.items()},
)
out = JointPlanSearcher(cm, est, SearchConfig(workers=0)).search(g)
dm, _ = target_device_map(out.best.plan.to_target_plan())
print("表:", g.relations, "| 预计最优耗时(ms):", round(out.best.total_ms, 2))
print("生成的 PG-Strom 控制指令:", dm)
'

# 3. 校验阶段 5 冻结实验数据的 SHA-256 指纹（确认全部 10/10 完好无损）
(cd results/stage5/frozen && sha256sum -c checksums.sha256)
```
