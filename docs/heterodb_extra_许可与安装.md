# HeteroDB Extra 许可与安装

> 日期：2026-11-17
> 目的：启用多 GPU，完成阶段 6 Pinned 多趟标定

## 1. 当前证据

启动日志：

```text
HeteroDB Extra module is missing
GPU1 ... WAS NOT VALIDATED
GPU2 ... WAS NOT VALIDATED
GPU3 ... WAS NOT VALIDATED
PG-Strom: GPU0 NVIDIA GeForce RTX 4090 ...
```

只有 GPU0 可用，因此分区数不能超过 1，1 GB 以上的内层无法分成两区。

模块包已下载并解包到 `/home/xsy/GGQO/heterodb-extra`，直接加载报错：

```text
dlopen failed: undefined symbol: cuFileStreamRegister
```

当前 `libcufile.so.0` 来自 `/usr/local/cuda/lib64`，不包含该符号。模块版本与已安装的 cuFile 不匹配。

当前用户 `xsy` 没有 sudo 权限。

## 2. 需要的外部条件

1. HeteroDB 商业许可证，按 GPU UUID 授权，`nr_gpus` 至少为 4；
2. 与已安装 CUDA/cuFile 匹配的 `heterodb-extra` 版本，或把 `nvidia-gds` 升级到包含 `cuFileStreamRegister` 的版本；
3. root 权限，用于安装模块到 `/usr/lib64` 与写许可证到 `/etc/heterodb.license`。

## 3. 许可申请模板

```text
Subject: HeteroDB Extra license request for PG-Strom (4 x RTX 4090)

Organization: <组织名称>
Contact: <姓名与邮箱>
Purpose: research on heterogeneous query optimization with PG-Strom

Environment:
- OS: Ubuntu 22.04.5 LTS
- PostgreSQL: 17.11
- PG-Strom: 6.2.0 (master snapshot)
- CUDA: 12.8 build, runtime 13.0
- NVIDIA driver: 580.178.04
- GPUs: 4 x NVIDIA GeForce RTX 4090 48GB

GPU UUIDs:
- GPU-5e6f4cef-224b-b725-9be9-cae5d88a6e47
- GPU-b9698b57-47b5-4eae-1afd-cc972b132931
- GPU-013abdc1-2c8a-759c-011d-ab85b2c6a010
- GPU-7d95cac8-8081-78ff-25ef-a9d722bcaeab

Requested: license covering 4 GPUs
```

联系入口：HeteroDB 官网 <https://heterodb.github.io/> 的销售/联系页面。

## 4. 安装步骤（管理员执行）

```bash
# 1. 安装模块（选择与当前 CUDA 匹配的版本）
sudo dpkg -i heterodb-extra_<version>_amd64.deb
ls -l /usr/lib64/heterodb_extra.so

# 2. 放置许可证
sudo cp heterodb.license /etc/heterodb.license
sudo chmod 600 /etc/heterodb.license

# 3. 重启
bash /home/xsy/GGQO/restart_db.sh
```

## 5. 验证

日志应出现：

```text
HeteroDB Extra module loaded [api_version=...]
HeteroDB License: { ... "nr_gpus" : 4 ... }
PG-Strom: GPU0 ... GPU1 ... GPU2 ... GPU3 ...
```

随后运行多分区查询：

```sql
SET max_parallel_workers_per_gather = 0;
SET pg_strom.cpu_fallback = 'off';
SET pg_strom.enable_gpupreagg = 'off';
SET pg_strom.pinned_inner_buffer_threshold = '1MB';
SET pg_strom.pinned_inner_buffer_partition_size = '1024MB';
EXPLAIN (ANALYZE, VERBOSE)
SELECT count(*), sum(i.c1 + ... + i.c50)
FROM outer_t o JOIN inner_t i ON o.k = i.k;
```

预期日志出现 `GGQO_PINNED ... partitions=2`，查询成功。

## 6. 备注

- 模块 API 版本需与 PG-Strom 匹配，过旧会提示 `HeteroDB Extra module API-version [...] is too old`；
- 许可证包含到期时间与 GPU UUID 列表，更换 GPU 需重新签发；
- 安装模块前先确认 `ldd /usr/lib64/heterodb_extra.so` 无缺失符号。
