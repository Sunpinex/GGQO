# PG-Strom 异构可微代价模型：现代码审计报告与灰盒重构方案

> 审计对象：`src/ggqo/costmodel.py`（版本 `stage7-2026-11-17`）  
> 重构目标：构建支持端到端反向传播（PyTorch）的“80% 白盒物理骨架 + 20% 受限残差 MLP”灰盒代价模型，服务于 CPU-GPU 异构执行计划的连续梯度搜索。

---

## 一、现代码（`costmodel.py`）核心问题清单

### 1. 严重物理与逻辑 Bug
1. **CPU Join 误计 GPU 启动费与 PCIe 传输费**：`join_ms()` 中无论设备是 CPU 还是 GPU，均先计算 `98.29 ms + transfer_ms(build_bytes) + mib * 5.05`，CPU 分支仅在最后除以并行加速比，严重扭曲 CPU/GPU 性价比判断。
2. **Join 缺失探测侧（Probe）与输出物化开销**：`join_ms()` 仅输入 `build_bytes`，忽略外表行数/字节数与输出行数，导致相同内表连接极小外表与极大外表预测耗时完全一致。
3. **缓存命中错误缩放固定启动延迟**：`scan_ms()` 对包含 `startup` 的总串行时间整体乘以 `CACHE_FACTOR (0.298)`，错误地缩减了固定的 GPU 内核启动延迟。
4. **总入口单算子互斥**：`estimate()` 使用 `if plan.get("build_bytes"): join_ms else: scan_ms`，无法对包含多算子（Scan + Multi-Join + Agg）的完整执行计划树求和，且同时存在扫描与连接字段时会丢弃扫描耗时。

### 2. 架构与数学建模缺陷
5. **非可微实现**：仅依赖 Python `math` 标准库，大量使用离散字符串分支（`if device == "gpu"`）、硬阈值（`>=`）与取整（`math.ceil`），无法直接对连续决策变量求导；且 GPU 扫描幂律 `rows ** 0.735` 在 `rows = 0` 处存在无穷大梯度风险。
6. **扫描忽略行宽与 Roofline 机制**：`scan_ms()` 仅依赖行数，不区分窄表与宽表的字节数差异，无法区分计算受限与显存带宽受限。
7. **并发干扰硬编码单一查询**：`INTERFERENCE = {"default": 0.12, "tpch_q10": 0.61}` 绑定具体测试 SQL 名称，无法泛化至 TPC-DS / JOB 等新查询，且未区分 CPU 与 GPU 带宽拥塞拐点。
8. **缺失跨设备传输与显存软屏障**：未计算计划树相邻算子设备切换导致的 PCIe 乒乓搬运费；未将显存峰值与多趟重扫/不可执行分区转化为连续梯度惩罚。
9. **缺失残差学习模块**：未接入受限幅度的轻量神经网络残差以吸收行存解包与引擎调度等非解析误差。

### 3. 孤儿代码与工程隐患
10. **四个已标定功能未接入 `estimate()`**：`FUSION_FACTOR (0.90)` 全文零调用；`peak_mib()`、`pinned_plan()`、`parallel_workers()` 均未被 `estimate()` 调用；`scan_ms()` 的 `cache_hit` 参数在 `estimate()` 中未传递。
11. **冗余闲置参数**：`JOIN["ms_per_mib"] (5.09)`、`PINNED["min_threshold_mib"] (1)`、`PINNED["trigger_estimate_mib"] (17.0)`、`PARALLEL_RULE["gain_threshold"] (0.05)` 均未参与计算。
12. **单位与边界隐患**：PCIe 使用十进制 GB（`1e9`）而 Join/Pinned 使用二进制 MiB（`1024^2`）；`pinned_plan()` 因先取 `min(divisor, n_gpus)` 再除以 `n_gpus` 导致 `rescans` 恒小于等于 1；`scan_ms()` 未防御负行数输入。

---

## 二、保留的已有标定资产（无需推倒重来）

重构时应直接复用现代码中已通过实测标定的硬件常数与工程认知，统一迁移至 `hardware_config.json`：
- PCIe 有效带宽：`PCIE_GB_S = 25.0`（或最新实测值）
- 缓存命中数据读取折减：`CACHE_FACTOR = 0.298`（改为仅作用于数据读取项）
- 算子融合实测中位收益：`FUSION_FACTOR = 0.90`（用作融合模块校验锚点）
- CPU 多进程并行加速曲线：`A = 7.9, b = 0.14`
- 毫秒与 PostgreSQL 代价换算系数：`MS_PER_COST = 0.0037`
- PG-Strom Pinned Inner Buffer 的 GPU 分区数硬上限约束（超出可用 GPU 数会报错）

---

## 三、目标代价模型设计：PyTorch 可微灰盒架构

### 1. 总体公式
对执行计划图 G = (V, E)，给定每个算子的连续设备决策 q_i in [0, 1]（0=CPU, 1=GPU）与每条可融合边的连续融合决策 f_uv in [0, 1]：

    T_hat(phi) = T_white(phi) * (1 + 0.3 * tanh(MLP_omega(x_plan)))

其中白盒总耗时：

    T_white(phi) = sum_{i in V} [ T_iso_i(q_i) * M_conc_i(q) ]
                 + sum_{(u,v) in E} T_xfer_uv(q_u, q_v, f_uv)
                 + P_mem(q)

### 2. 五大可微白盒积木规格

#### 积木 1：单算子隔离耗时 T_iso_i(q_i)
- 连续混合：`T_iso_i = (1 - q_i) * T_cpu_i + q_i * T_gpu_i`
- Roofline 光滑合并（替代硬 max）：
  `T_work = (1 / tau) * log(exp(tau * t_comp) + exp(tau * t_mem))`
- 扫描算子：使用 `bytes = rows * row_width`，`cache_hit` 仅缩放 `T_work`，不缩放固定 `startup`；CPU 端保留并行加速比。
- 连接算子：CPU 与 GPU 分开建模（CPU 不计 GPU startup 与 PCIe 传输），同时计入 `build_bytes`（建表）、`probe_bytes`（外表探测）与 `out_bytes`（结果物化）。

#### 积木 2：跨设备 PCIe 过路费 T_xfer_uv
- 平滑设备切换指示：`switch_uv = sqrt((q_u - q_v)^2 + eps)`（避免 0 点不可导）
- 边传输耗时：`T_base_xfer = switch_uv * (edge_bytes / pcie_bw + dma_startup)`
- 若表有显存驻留连续变量 `r_d in [0, 1]`，首次加载过路费乘以 `(1 - r_d)`。

#### 积木 3：算子融合打折
- 有效融合度：`f_eff = f_uv * q_u * q_v`
- 按 `(1 - f_eff)` 同步折减：下游算子的 GPU 启动延迟、中间结果读写与边传输开销。

#### 积木 4：峰值显存与溢出/多趟重扫软屏障 P_mem(q)
- 统计每个算子的 GPU 显存占用（哈希表 + 聚合分组 + 64MB 缓冲块），结合底座显存，用 `LogSumExp` 计算整条计划的平滑显存峰值 `M_peak`。
- 对多趟重扫（超阈值）使用平滑 `sigmoid` 阶梯倍增外表扫描代价；对超出显存上限 `M_cap` 或超过可用 GPU 分区数的非法配置，叠加平滑软屏障：
  `P_oom = lambda_oom * softplus(M_peak - M_cap)`。

#### 积木 5：负载驱动的并发堵车倍率 M_conc_i(q)
- 废除按 SQL 名字查表，改为按同时间窗 GPU/CPU 带宽总负载比 `rho_gpu`、`rho_cpu` 动态计算：
  `M_conc_i = 1 + q_i * alpha_gpu * softplus(rho_gpu - rho_knee) + (1 - q_i) * alpha_cpu * softplus(rho_cpu - 1)`
- 若多分支存在耦合，采用最多 3 轮阻尼不动点迭代（`0.5 * old + 0.5 * new`）保证数值稳定与梯度顺畅回传。

### 3. 轻量残差 MLP 规格
- 输入：8–12 维计划级汇总特征（总扫描/建表/探测字节、平均行宽、平均 GPU 倾向、期望跨设备次数、显存占用比、并发度等）。
- 结构：`Linear(d, 32) -> SiLU -> Linear(32, 1)`，末层权重初始化为 0。
- 限幅：输出经 `0.3 * tanh(...)` 锁死在 [-30%, +30%]，防止黑盒网络破坏白盒梯度单调性。

---

## 四、PyTorch 极简骨架参考（可直接按积木分步扩展与单测）

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GreyBoxHeteroCostModel(nn.Module):
    def __init__(self, hw_cfg: dict, plan_feat_dim: int = 8, use_residual: bool = False):
        super().__init__()
        self.hw = hw_cfg
        self.use_residual = use_residual
        self.residual_mlp = nn.Sequential(
            nn.Linear(plan_feat_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        # 末层零初始化：训练前严格退化为纯白盒模型
        nn.init.zeros_(self.residual_mlp[-1].weight)
        nn.init.zeros_(self.residual_mlp[-1].bias)

    @staticmethod
    def smooth_max(a: torch.Tensor, b: torch.Tensor, tau: float = 5.0) -> torch.Tensor:
        return torch.logsumexp(torch.stack([a * tau, b * tau], dim=-1), dim=-1) / tau

    def op_scan_ms(self, rows, row_width, q, workers=0.0, cache_hit=0.0):
        bytes_total = rows.clamp(min=0.0) * row_width
        cache_scale = 1.0 - cache_hit * (1.0 - self.hw["cache_factor"])

        # CPU Roofline + 并行加速（缓存仅缩放数据工作项）
        cpu_work = self.smooth_max(
            bytes_total / self.hw["cpu_bw_b_per_ms"],
            rows * self.hw["cpu_ms_per_row"],
        ) * cache_scale
        cpu_speedup = 1.0 + self.hw["par_A"] * (1.0 - torch.exp(-self.hw["par_b"] * workers))
        t_cpu = self.hw["cpu_scan_startup"] + cpu_work / cpu_speedup

        # GPU Roofline（无 0 点梯度爆炸）
        gpu_work = self.smooth_max(
            bytes_total / self.hw["gpu_bw_b_per_ms"],
            rows * self.hw["gpu_ms_per_row"],
        ) * cache_scale
        t_gpu = self.hw["gpu_scan_startup"] + gpu_work
        return (1.0 - q) * t_cpu + q * t_gpu

    def op_join_ms(self, build_bytes, probe_bytes, out_bytes, q, workers=0.0):
        # CPU 连接：仅计算 CPU 建表+探测+输出，不扣 GPU 启动费与 PCIe 传输费
        cpu_work = (
            build_bytes * self.hw["cpu_join_build_ms_per_b"]
            + probe_bytes * self.hw["cpu_join_probe_ms_per_b"]
            + out_bytes * self.hw["cpu_mat_ms_per_b"]
        )
        cpu_speedup = 1.0 + self.hw["par_A"] * (1.0 - torch.exp(-self.hw["par_b"] * workers))
        t_cpu = self.hw["cpu_join_startup"] + cpu_work / cpu_speedup

        # GPU 连接：GPU 启动 + GPU 建表/探测/输出（跨设备传输统一由边模块计费）
        t_gpu = (
            self.hw["gpu_join_startup"]
            + build_bytes * self.hw["gpu_join_build_ms_per_b"]
            + probe_bytes * self.hw["gpu_join_probe_ms_per_b"]
            + out_bytes * self.hw["gpu_mat_ms_per_b"]
        )
        return (1.0 - q) * t_cpu + q * t_gpu

    def edge_transfer_ms(self, edge_bytes, q_u, q_v, f_uv, eps: float = 1e-6):
        switch = torch.sqrt((q_u - q_v) ** 2 + eps)
        f_eff = f_uv * q_u * q_v
        xfer = switch * (edge_bytes / self.hw["pcie_b_per_ms"] + self.hw["dma_startup_ms"])
        return xfer * (1.0 - f_eff)

    def mem_barrier_ms(self, op_gpu_mibs, q):
        # 平滑峰值显存 + 超限软惩罚
        active_mibs = self.hw["base_mib"] + op_gpu_mibs * q
        peak_mib = torch.logsumexp(active_mibs * 0.1, dim=-1) / 0.1
        overflow = F.softplus(peak_mib - self.hw["vram_cap_mib"])
        return self.hw["lambda_oom"] * overflow

    def forward(self, t_white_ms: torch.Tensor, plan_feats: torch.Tensor) -> torch.Tensor:
        if not self.use_residual:
            return t_white_ms
        delta = 0.3 * torch.tanh(self.residual_mlp(plan_feats).squeeze(-1))
        return t_white_ms * (1.0 + delta)
```

---

## 五、五步落地与验收纪律

1. **统一配置表**：将现有标定常数与补测的 CPU Join / Probe 速率统一写入 `hardware_config.json`，统一采用字节（Byte）与毫秒（ms）基准单位。
2. **逐块单测与手算对账**：按“积木 1 → 积木 5”逐个编写并独立验收（如：同在 GPU 时传输费必须为 0；CPU Join 不得含 98.29 ms 启动费；单任务并发倍率必须为 1.0）。
3. **纯白盒裸跑对账**：关闭 `use_residual`，在 50–100 条真实 `EXPLAIN ANALYZE` 计划上核对分项误差与排序一致性（Pairwise Ranking Accuracy），扫清物理 Bug。
4. **冻结白盒、训练受限 MLP**：打开 `use_residual=True`，冻结全部硬件常数，仅训练 2 层 MLP 吸收残差并在独立留出集验收，确认无过拟合。
5. **梯度求导体检**：冻结全部模型参数，仅对滑块 `q`、`f` 开启 `requires_grad=True`，运行 50 步梯度下降，确认无 `NaN`/梯度消失，且大表重计算自动滑向 `q -> 1`（GPU）、极小表或重传输窄任务自动滑向 `q -> 0`（CPU）。