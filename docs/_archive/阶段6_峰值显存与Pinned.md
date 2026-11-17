# 阶段 6 峰值显存与 Pinned

> 实施阶段 6｜逐项补齐：聚合峰值与 Pinned
> 日期：2026-11-17
> 证据：[`results/stage6/peak_sampled.json`](../results/stage6/peak_sampled.json)

## 1. 显存采样函数

为精确读取设备空闲显存，在 PG-Strom 中新增 SQL 函数：

```sql
SELECT pgstrom.gpu_mem_info();   -- 返回 "free,total"（字节）
```

实现位于 `misc.c`，使用驱动 API `cuMemGetInfo`，每次调用创建并销毁临时上下文。

## 2. 聚合峰值

查询执行期间每 50 ms 采样一次，峰值 = 基线空闲 − 最小空闲。

基线空闲 39434387456 字节，总显存 50864390144 字节。

| 查询 | 分组数 | 执行时间 (ms) | 峰值显存 (MiB) |
| --- | --- | --- | --- |
| group_2400 | 2400 | 556.7 | 1596 |
| group_150k | 150000 | 1488.9 | 1598 |
| group_1_5m | 1500000 | 6504.6 | 1836 |

拟合：峰值 = 1596 MiB + 分组数 × 0.00016 MiB，已写入 `costmodel.peak_mib`。

## 3. Pinned 路径

在 q10 上设 `pinned_inner_buffer_threshold = '1MB'`，服务端日志出现：

```text
LOG: GGQO_PINNED depth=1 nitems=150000 usage=33976200 bytes=71290704 partitions=0
```

说明 Pinned 建立函数被调用，构建侧 15 万行、数据 33.9 MB、缓冲 71.3 MB、分区数为 0。

随后执行失败：

```text
ERROR: gpu_service.c:1984  failed on cuStreamSynchronize: CUDA_ERROR_ASSERT
```

64 MB 阈值下同一查询正常。

## 4. 结论

- Pinned 路径能被触发并记录参数；
- Pinned 在单分区、71 MB 缓冲的执行阶段触发 CUDA 断言，查询失败；
- 多趟与重扫次数无法标定；
- 这是 PG-Strom 在该环境下的缺陷，不是测量口径问题。

## 5. 边界

- 峰值采样包含服务端固定开销，只用于相对比较；
- Pinned 只在 q10 上验证，q9 同样断言；
- 重扫次数没有成功样本。
