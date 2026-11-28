# GGQO 项目协作说明

- 从 `README.md` 了解活动目录和本机入口，从 `docs/实验设计.md` 与 `docs/代价模型方案.md` 了解研究设计。
- 使用本机 Ubuntu 环境和 `~/venvs/ggqo/bin/python`。连接配置在 `configs/local.yaml`，查询从 `data/` 读取。
- 在实验命令中显式指定 `results_local/` 下的新输出路径。先验证单条查询、实际设备和结果记录，再启动批量。
- 修改 `src/ggqo/` 后运行 `~/venvs/ggqo/bin/python -m pytest tests/test_package.py` 及相关测试。硬件参数以本机实测为准。
- `archive/` 用于找回非活动文件。活动代码、测试和配置的输入放在活动目录内。
