# 阶段 6 Pinned 缺陷诊断

> 实施阶段 6｜Pinned 路径问题定位
> 日期：2026-11-17
> 证据：`gpu_service.c` 日志、`cuda_gpujoin.cu` 断言

## 1. 现象

- 64 MB 阈值：q10 正常；
- 1 MB 阈值：q10 报 `CUDA_ERROR_ASSERT`，q9 同样失败；
- 服务端日志显示 Pinned 建立被调用。

## 2. 断言位置

开启 `CUDA_LAUNCH_BLOCKING=1` 后，日志给出内核与条件：

```text
cuda_gpujoin.cu:27: kern_buffer_reconstruction(...):
Assertion `kds_dst->format == KDS_FORMAT_HASH && kds_src->format == KDS_FORMAT_HASH' failed.
```

## 3. 格式确认

在建立日志中加入 `fmt` 后：

```text
LOG: GGQO_PINNED depth=1 fmt=1 nitems=150000 usage=33976200 bytes=71290704 partitions=0
```

`fmt=1` 为行格式，不是 HASH。

## 4. 两条路径的结果

| 路径 | 条件 | 结果 |
| --- | --- | --- |
| 重建 | 多块且 HASH | 行格式触发断言 |
| 零拷贝 | 单块或非 HASH | 报 `unable to obtain GPU Query Buffer` |

加格式门控后断言消失，但零拷贝仍失败，查询返回错误。

## 5. 修复

在 `cuda_gpujoin.cu` 的重建内核中加入行格式分支：按行拷贝元组、写回行索引，不再要求 HASH。

服务端同时按格式决定是否分配哈希槽：

- HASH 格式按 `KDS_GET_HASHSLOT_WIDTH` 分配；
- 行格式 `hash_nslots = 0`。

修复后版本 `5bf00079`，重建路径对行格式可用。

## 6. 验证

q10 在 1 MB 阈值下执行成功：

| 配置 | 结果行数 | 结果摘要 | 时间 (ms) |
| --- | --- | --- | --- |
| 原生 | 20 | 2722004881590514 | 517.4 |
| Pinned 1 MB | 20 | 2722004881590514 | 528.6 |
| Pinned 64 MB | 20 | 2722004881590514 | 518.3 |

结果一致，耗时接近。

## 7. 多趟可达性

为触发多分区，构造 300 万行、500 字节宽列的 `big_build` 表，并把它带入连接：

- 只取 id 列时，构建缓冲约 72 MB；
- 取宽列时，构建侧预计超过 1 GB；
- 但计划始终是 CPU 并行哈希连接，未出现 GpuJoin；
- 降低 GPU 代价参数、强制设备、调整连接顺序都未改变；
- 因此 `partitions` 始终为 0。

分区下限是 1024 MB，当前无法在 GPU 连接路径上构造出超过 1 GB 的内层，多趟与重扫次数没有样本。

补充尝试（2026-11-17）：

| 尝试 | 结果 |
| --- | --- |
| 关闭并行 + 强制 GPU | 仍是 CPU 哈希连接 |
| 降低 GPU 启动/元组/算子代价 | 仍是 CPU 哈希连接 |
| 宽文本列 `count(b.pad)` | 仍是 CPU 哈希连接 |
| 文本连接键 | 仍是 CPU 哈希连接 |
| 多种连接顺序 | `partitions` 始终为 0 |

判断：PG-Strom 对超过 1 GB 的构建侧没有生成 GpuJoin 路径，问题在路径生成阶段，不在代价比较。
