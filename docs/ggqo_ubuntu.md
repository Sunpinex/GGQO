# GGQO 项目本地 Ubuntu 迁移与工作流调整指南

> 适用场景：从“本地 Windows 写代码 + 远程 Linux 服务器跑实验”切换为“本地双系统（Windows + Ubuntu），在本地 Ubuntu 完成开发、Agent 协作与实验验证”。

---

## 一、核心结论：不要新建项目，直接沿用原仓库

强烈建议**不要**在 Ubuntu 中推倒新建一个独立项目，而是直接在 Ubuntu 原生目录克隆原有的 Gitee `ggqo` 仓库，通过**新建 Git 分支 + 切换本地配置**平滑接管。

保留原仓库的三个核心理由：
1. **复用已沉淀的实验底座**：仓库内已经具备完整的 `src/ggqo/` 执行框架、TPC-H / TPC-DS 查询集（`data/`）以及固定的数据集切分配置（`configs/splits.json`），新建项目只会产生大量无意义的重复搬运。
2. **保住旧服务器历史基线**：原有 `results/` 中归档了旧服务器的完整实验结果，保留在原仓库中便于后续写论文时核对口径与对比分析。
3. **消除跨系统开发摩擦**：过去在 Windows 改代码再传服务器运行属于迫不得已；现在本地已有 Ubuntu，将“写代码 + 用 Agent + 跑实验”全部留在 Ubuntu 内一条龙闭环，效率最高、排错最快。

---

## 二、新旧工作流对比与双系统分工

| 环节 | 原模式（Windows + 远程服务器） | 调整后模式（Ubuntu 主力 + Gitee 同步） |
| :--- | :--- | :--- |
| **代码编写与调试** | 在 Windows 修改代码 | 直接在 Ubuntu 使用编辑器修改并即时运行测试 |
| **Coding Agent 协作** | 跨系统改完再上传运行 | 在 Ubuntu 项目目录直接运行 Codex CLI / Harness，实现“改代码 $\rightarrow$ 跑测试”闭环 |
| **Git 分支策略** | 在主分支直接推进 | 冻结 `master` 作为旧服务器基线存档，新建 `local-ubuntu` 分支推进本地实验 |
| **环境配置文件** | 使用 `configs/server.yaml` | 保持 `server.yaml` 不变，启用并维护 `configs/local.yaml` |
| **实验产物存放** | 写入 `results/` | 本地新硬件产物写入 `results_local/`，避免覆盖或混淆旧服务器数据 |
| **Windows 职责** | 开发主力 | 退居为论文写作、画图、阅读文献与日常办公，通过 `git pull` 获取最新结果 |

> **双系统重要避坑红线**：即使 Ubuntu 可以直接看到 Windows 的 C 盘文件夹，也**严禁直接在挂载的 Windows NTFS 分区（如 `/media/...`）中改代码、建虚拟环境或跑训练**。Windows 快速启动会导致分区被挂载为只读，且 NTFS 权限机制会引发 Git 状态混乱和 `.sh` 脚本无法执行。一切开发和实验必须在 Ubuntu 原生目录（如 `~/projects/ggqo`）中进行。

---

## 三、Ubuntu 平滑接管原项目的 5 个步骤

### 步骤 1：在 Ubuntu 原生目录克隆仓库并创建本地分支

打开 Ubuntu 终端执行（若已从 C 盘拷贝，请确保删除原目录下可能残留的 Windows `.venv` 文件夹）：

```bash
mkdir -p ~/projects && cd ~/projects
git clone https://gitee.com/sunpine1001/ggqo.git
cd ggqo
git checkout -b local-ubuntu
```

* **验收标准**：运行 `git branch` 确认当前处于 `local-ubuntu` 分支，运行 `git status` 工作区干净。

---

### 步骤 2：搭建 Ubuntu 专属 Python 环境并安装开发包

先运行 `nvidia-smi` 确认本地显卡状态，随后创建独立虚拟环境并以可编辑模式安装 `ggqo`：

```bash
python3 -m venv ~/venvs/ggqo
source ~/venvs/ggqo/bin/activate
pip install --upgrade pip

# 若本地有 NVIDIA 独立显卡：
pip install torch numpy pyyaml scikit-learn pytest psycopg2-binary

# 若仅需先在 CPU 上调试与训练轻量残差模型：
# pip install torch --index-url https://download.pytorch.org/whl/cpu
# pip install numpy pyyaml scikit-learn pytest psycopg2-binary

# 以开发模式安装仓库代码（修改 src/ggqo/ 后立即生效）
pip install -e .
```

* **验收标准**：运行 `python -c "import torch, ggqo; print(torch.__version__, torch.cuda.is_available())"` 无报错并正常打印版本信息。

---

### 步骤 3：切换本地配置并清理旧服务器硬编码

仓库已预留 `configs/local.yaml`，按本地单机环境完成以下四处核对（保持 `configs/server.yaml` 原样不动）：

1. **数据库与路径配置**：修改 `configs/local.yaml` 和 `configs/env_fixed.json`，将主机地址改为 `127.0.0.1`（或 `localhost`），更新本地端口、库名、用户名及数据路径。
2. **GPU 卡号排查**：原仓库包含如 `restart_db_gpu3.sh` 等绑定旧服务器 3 号卡的脚本；本地双系统通常为单卡，需检查相关脚本和配置中的 `CUDA_VISIBLE_DEVICES` 或设备编号并改为 `0`。
3. **修复脚本执行权限**：
   ```bash
   chmod +x scripts/*.sh restart_db_gpu3.sh
   ```
4. **运行基础包单元测试**：
   ```bash
   pytest tests/test_package.py
   ```

* **验收标准**：`pytest` 全部测试项显示 `passed`，且无旧服务器绝对路径引发的报错。

---

### 步骤 4：隔离输出目录并重跑本地微基准标定

换成本地电脑后，CPU 核数、GPU 型号、显存容量及 PCIe 带宽均已改变，旧 `costmodel.py` 中写死的硬件常数（如 `PCIE_GB_S = 25.0`、扫描/连接速率、`base_mib = 1596.0` 等）不再适用于本地机器。

1. 在本地配置中将输出根目录指向新目录（例如 `results_local/`），彻底隔离旧服务器的 `results/` 目录。
2. 优先在本地重跑微基准标定脚本（如 `scripts/stage6_bandwidth.cu`、`scripts/stage6_microbench.py` 等），并将新测得的本地硬件参数整理写入独立的配置文件（例如 `configs/hardware_local.json`）。
3. 若准备推进灰盒代价模型重构，顺带补测 3 组缺失的基础单项 SQL：
   * 宽表 vs 窄表扫描（标定按字节计算的真实带宽）；
   * 纯 CPU 哈希连接（区分 Build 与 Probe 速率，修复原代码 CPU 连接误扣 GPU 启动费和 PCIe 传输费的问题）；
   * GPU 哈希连接探测扩展（固定 Build，放大 Probe 外表规模）。

* **验收标准**：新标定数据与本地 `nvidia-smi` 显示的硬件规格量级吻合，且 `git status` 显示原有 `results/` 目录未被修改。

---

### 步骤 5：跑通单条最小链路并固定 Git 同步习惯

不要一开始就启动全量 TPC-DS 评测，先运行单条查询或冒烟脚本（如 `scripts/stage4_smoke.py`），确认“Python 代码 $\rightarrow$ 本地 PG-Strom $\rightarrow$ JSON/JSONL 结果落盘”整条链路通畅。

此后固定日常研发节奏：
1. **在 Ubuntu 内完成闭环**：编写代码、用 Agent 迭代修改、运行训练与验证实验。
2. **阶段性提交并推送至 Gitee**：
   ```bash
   git add -A
   git commit -m "chore: adapt local ubuntu config and hardware calibration"
   git push -u origin local-ubuntu
   ```
3. **切回 Windows 查看与写论文**：在 Windows 仓库目录中执行 `git pull`，直接同步最新代码和实验结果，杜绝双系统手动拷文件导致的版本错乱。

* **验收标准**：冒烟测试正常产出包含毫秒级实测耗时的输出文件；Gitee 网页端可见 `local-ubuntu` 分支及最新提交记录。

---

## 四、在 Ubuntu 中配合 Codex CLI / Harness 的规范建议

为了防止 Coding Agent 在修改代码时误用系统 Python、破坏历史实验数据或跳过验证，建议在仓库根目录新增一份精简的 `AGENTS.md`（作为项目级 Harness 约束文件）：

```markdown
# GGQO Agent 协作规范
- 项目结构与实验背景先阅读 `PROJECT_MAP.md`、`docs/项目说明.md` 与 `docs/代码导读.md`。
- 运行 Python 与测试必须使用虚拟环境：`~/venvs/ggqo/bin/python` 和 `~/venvs/ggqo/bin/pytest`。
- 所有本地实验结果写入 `results_local/`，严禁修改或覆盖 `results/` 中的历史归档数据。
- 严禁修改 `configs/server.yaml`；本地配置统一在 `configs/local.yaml` 中调整。
- 每次改动 `src/ggqo/` 后，必须运行 `pytest tests/test_package.py` 及对应模块的单测脚本确认通过。
```

**日常派活纪律**：
* 每次启动大型重构前（例如重构可微灰盒代价模型），先从 `local-ubuntu` 再切一个功能分支（如 `git checkout -b feat/greybox-costmodel`），方便随时 `git diff` 审查或回滚。
* 下达指令时自带明确的验收命令（例如“修改完成后运行单元测试并打印纯白盒 Q-Error 与梯度体检结果”），让 Agent 自主完成报错修复。

---

## 五、迁移完成后的下一步：代价模型重构衔接清单

当上述本地环境和基础链路跑通后，即可直接在 Ubuntu 上按以下顺序推进可微灰盒代价模型的迭代：

1. **按模板切分数据**：按 SQL 查询模板（对齐 `configs/splits.json`）切分训练/验证/独立测试集，避免同一条 SQL 的不同计划泄漏进测试集。
2. **逐块落地 PyTorch 可微白盒骨架**：按“单算子 Roofline 耗时 $\rightarrow$ 边级 PCIe 传输 $\rightarrow$ 融合折减 $\rightarrow$ 平滑峰值显存与软屏障 $\rightarrow$ 负载驱动并发倍率”5 块积木逐个实现并做手算单元测试。
3. **纯白盒裸跑对账**：关闭残差模块，检查 Q-Error 与成对排序准确率（Pairwise Ranking Accuracy），排查并修清所有物理逻辑误差。
4. **冻结白盒，训练受限 MLP 残差**：使用对数空间损失函数训练 2 层轻量 MLP，通过 $0.3 \times \tanh(\cdot)$ 将修正权限锁定在 $\pm 30\%$ 以内。
5. **执行梯度求导体检**：冻结模型全部参数，仅对连续滑块 $q, f$ 开启求导，运行 50 步梯度下降，确认无 `NaN`/梯度消失且大表重计算滑向 GPU、极小表滑向 CPU，再接入 `search.py` 进行端到端联合搜索实验。