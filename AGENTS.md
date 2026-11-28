# GGQO 项目协作说明

- 阅读 `PROJECT_MAP.md`、`docs/项目说明.md` 和 `docs/代码导读.md`，了解现有实现与实验流程。
- 本项目在现有 GGQO 代码上重构，使用本地 Ubuntu 环境。运行 Python 用 `~/venvs/ggqo/bin/python`。
- 本地数据库连接使用 `configs/local.yaml`。查询从 `data/` 读取，输出路径在实验命令中显式指定。
- 修改 `src/ggqo/` 后运行 `~/venvs/ggqo/bin/python -m pytest tests/test_package.py` 及相关模块测试。
- 用单条查询验证数据库执行与结果记录，再启动批量实验。硬件参数以本机实测为准。
