# 阶段 6 Pinned 标定与边界

> 日期：2026-11-17
> 证据：`results/stage6/pinned_verify.json`、`pinned_onegpu.json`、服务器日志

## 1. 许可证与四卡

本机持有 HeteroDB 试用许可证，覆盖四张 RTX 4090 的 UUID，有效期至 2027-02-28。加载日志：

```text
HeteroDB Extra module loaded [api_version=20250316,...]
HeteroDB License: { ... "nr_gpus" : 4 ... }
PG-Strom: GPU0 ... GPU1 ... GPU2 ... GPU3 ...
```

## 2. Q10 对照

| 配置 | 行数 | 摘要 | 时间 |
| --- | --- | --- | --- |
| 未启用 Pinned | 20 | 2722004881590514 | 651.0 ms |
| Pinned 1 MB | 20 | 2722004881590514 | 295.6 ms |
| Pinned 64 MB | 20 | 2722004881590514 | 630.3 ms |

结果一致；Pinned 触发时省去主机侧内层缓冲构建与拷贝。

## 3. 阈值边界

Q10 的实际内层缓冲为 71291880 字节（68 MiB）。逐个阈值执行后，触发情况：

| 阈值 | 是否触发 |
| --- | --- |
| 2、5、10、15 MB | 是 |
| 20、25、30、64、68 MB | 否 |

规划器按估算大小判断，估算值落在 15 MB 与 20 MB 之间；模型取 17 MB 作为边界参考值。

## 4. 多分区

内层 1.37 GB 时触发两分区：

```text
NOTICE: pinned inner-buffer partitions (depth=1, divisor=2)
NOTICE: partition-0 (GPUs: 00000005)
NOTICE: partition-1 (GPUs: 0000000a)
```

融合计划下结果与未启用一致：6000000 行、149175000000。

非融合计划下同一查询只返回约一半：3000722 行、74581677700。多分区必须使用融合计划。

## 5. 重扫不可达

`gpu_join.c:2088`：

```c
if (divisor > numGpuDevAttrs)
    elog(ERROR, "# of inner-hash-partitions (%d) is larger than GPUs (%d) ...");
```

分区数不得超过已校验 GPU 数。重扫次数 $R=\lceil d/N \rceil$ 在 $d \le N$ 时恒为 1，本版本不会执行多趟重扫。

## 6. 模型接口

`costmodel.pinned_plan(buffer_bytes, threshold_mib, partition_mib, n_gpus)` 返回：

- `triggered`：是否启用；
- `partitions`：分区数，按宿主上限截断；
- `rescans`：重扫次数，在可执行范围内为 1；
- `supported`：原始分区数是否超过 GPU 数，超过时宿主会报错。

## 7. 验收结论

- Pinned 与 managed 两条机制的测量与边界已具备；
- 多分区在融合计划下可执行且结果正确；
- 重扫次数在本版本结构性为 1；
- 模型保留 managed 路径的代价，Pinned 以边界函数表达，不引入未经验证的倍率。
