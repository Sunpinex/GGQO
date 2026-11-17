# 阶段 6 Pinned 修复进展

> 日期：2026-11-17
> 环境：CUDA 12.8（conda 环境 `ggqo`），PostgreSQL 17.11，PG-Strom 6.2.0

## 1. 已解决的问题

| 问题 | 处理 | 结果 |
| --- | --- | --- |
| 重建内核要求 HASH，源为行格式 | 增加行格式分支 | 格式断言不再触发 |
| 目标头格式为 1 | 重建目标固定为 HASH | 设备端确认 `dst=104(h) src=104(h)` |
| 源缓冲预取报非法值 | 重建路径跳过预取 | 预取错误消失 |
| 哈希槽未初始化 | 分配后清零 | 已加入，但空结果未变 |

## 2. 未解决的问题

Pinned 1 MB 阈值查询返回 0 行：

| 配置 | 行数 | 摘要 | 时间 |
| --- | --- | --- | --- |
| 原生 | 20 | 2722004881590514 | 613.0 ms |
| Pinned 1 MB | 0 | 0 | 171.1 ms |
| Pinned 64 MB | 20 | 2722004881590514 | 590.6 ms |

设备日志显示第二次重建调用源为空：

```text
GGQO_KFMT dst=104(h) src=104(h) nitems=150000
GGQO_KFMT dst=104(h) src=104(h) nitems=0
```

## 3. 消费端排查结果

读回重建目标头，得到两次重建记录：

```text
GGQO_RECON dst nitems=150000 usage=33976200 nslots=320000 fmt=h
GGQO_RECON dst nitems=0      usage=0          nslots=320000 fmt=h
```

两次调用的日志均为 `depth=1`，源缓冲均为 150000 行加一个空块。也就是说，同一次查询里存在两套重建目标，其中一套为空；消费端取到空的那套时结果就是 0 行。

这说明问题在 Pinned 缓冲的建立范围与共享方式，不在重建内核的格式或计数。

进一步记录会话与源缓冲：

```text
GGQO_PINNED ... client=0x59b51ed85510 src=0x711d1c010c50 nsrc=2
GGQO_PINNED ... client=0x59b51ed84e50 src=0x711c1c00f460 nsrc=3
GGQO_RECON dst nitems=150000 ...
GGQO_RECON dst nitems=0 ...
```

两次重建来自两个不同的客户端会话，各自建立 Pinned 内层缓冲；其中一个会话的重建结果为空。消费端取到空缓冲时，查询结果就是 0 行。

修复方向是让重建结果在会话之间共享，或保证每个会话的源缓冲都有完整内层数据。这属于 Pinned 缓冲的生命周期与共享机制，超出局部修补范围。

单 GPU 复核（`pg_strom.device_map='0'`）仍返回 0 行：

| 配置 | 行数 | 摘要 | 时间 |
| --- | --- | --- | --- |
| 原生 | 20 | 2722004881590514 | — |
| Pinned 1 MB | 0 | 0 | 192.4 ms |
| Pinned 64 MB | 20 | 2722004881590514 | 612.1 ms |

因此多设备不是必要条件；执行连接的那个会话，其重建源缓冲本身就是空的。Pinned 内层由另一个会话构建，两者之间没有完成缓冲区所有权转移。

## 4. 环境与构建

- CUDA 12.8.93 位于 `/home/xsy/.conda/envs/ggqo`；
- 主机侧用系统 gcc/g++ 加 12.8 头文件编译；
- 构建命令：

```bash
make -C src CC=/usr/bin/gcc CXX=/usr/bin/g++ \
  CUDA_PATH=/home/xsy/.conda/envs/ggqo \
  CXXFLAGS="-O2 -fPIC -std=c++20 -fvisibility=hidden" \
  PG_CONFIG=/home/xsy/.conda/envs/ggqo/bin/pg_config -j32
```

- 安装为手动拷贝：`pg_strom.so` 到 `lib/`，`.cu` 与 `.h` 到 `share/pg_strom/`；
- `src/Makefile` 的 `install` 目标缺失，尚未修复；
- 运行时内核编译使用 `pg_strom.cuda_toolkit_basedir` 指向 conda 环境。

## 6. 干净构建验证

为区分缺陷来源，从基线提交 `687ab7d`（PG-Strom 6.2.0 源码，未含阶段 6 内核改动）提取干净源码到 `/home/xsy/GGQO/pg-strom-clean`，用 CUDA 12.8 重建并临时替换安装。

结果：

```text
clean build ok
src/cuda_gpujoin.cu 行格式分支计数: 0
q10 阈值 1MB: ERROR: gpu_service.c:1984 failed on cuStreamSynchronize: CUDA_ERROR_ASSERT
```

同一断言在未修改的重建内核上复现。随后同一会话的原生查询也失败，原因是设备断言污染了上下文。

结论：该缺陷存在于基线源码，阶段 6 的本地补丁没有引入它；补丁只是把失败形态从断言变为空结果，根因未变。

验证完成后已恢复带插桩的安装，GPU 服务就绪，普通查询正常。

## 8. 已实施的修复

缺陷位于 `__setupGpuJoinPinnedInnerBufferCommon`：

- 主机侧直接解引用设备缓冲头，格式字段读到垃圾值；
- 统计块数与字节数时未按 `GQBUF_KIND__FINAL_PROJECTION_BUFFER` 过滤，非投影缓冲被计入。

修复内容：

1. 用 `cuMemcpyDtoH` 把内层缓冲头拷回主机，再构造重建目标；
2. 只统计投影缓冲的块数与字节数；
3. 去掉此前为绕开断言加入的强制格式、跳过预取、哈希槽清零等临时改动；
4. 内核恢复为原始重建实现。

验证（TPC-H Q10，项目构建）：

| 配置 | 行数 | 摘要 | 时间 |
| --- | --- | --- | --- |
| 原生 | 20 | 2722004881590514 | 651.0 ms |
| Pinned 1 MB | 20 | 2722004881590514 | 295.6 ms |
| Pinned 64 MB | 20 | 2722004881590514 | 630.3 ms |

上游 master 源码上同样通过，Pinned 1 MB 为 619.7 ms，结果一致。

## 9. 多分区尝试

构建侧约 1.3 GB 的合成表连接已进入 GpuJoin，缓冲 1281.75 MB，但规划器的 Pinned 条件记录为：

```text
GGQO_PIN size_ok bufsz=1368011376 rows=3000006 width=404 gpuscan=0 gpujoin=0
```

内层路径为普通顺序扫描，不满足 Pinned 只接受 GPU 扫描或 GPU 连接路径的要求，因此 `partitions` 仍为 0。提高设备惩罚与代价覆盖都没有改变内层路径类型。

随后在连接规划中为普通扫描内层补建 GpuScan 路径，分区逻辑被触发，但报错：

```text
ERROR: # of inner-hash-partitions (2) is larger than GPUs (1) [partition-sz: 1024MB]
```

原因是 PG-Strom 启动时只有 GPU0 通过校验：

```text
HeteroDB Extra module is missing
GPU1 ... WAS NOT VALIDATED
GPU2 ... WAS NOT VALIDATED
GPU3 ... WAS NOT VALIDATED
```

`heterodbValidateDevice` 来自 HeteroDB Extra 模块；缺少该模块时只保留 GPU0。分区数受可用 GPU 数限制，构建侧超过 1024 MB 时至少需要 2 张可用 GPU。

因此多趟标定在本机受许可证限制：单张可用 GPU 无法运行 2 个以上分区。


## 10. 许可证启用后的多分区结果

本机已有 HeteroDB 试用许可证（4 GPU，有效期至 2027-02-28），配合已有的模块解包与路径重定向，无需 root 即可启用：

```text
HeteroDB Extra module loaded [api_version=20250316,...]
HeteroDB License: { ... "nr_gpus" : 4 ... }
PG-Strom: GPU0 ... GPU1 ... GPU2 ... GPU3 ...
```

合成表构建侧 6.5 GB 时的实测：

| 配置 | 行数 | 时间 | 分区数 |
| --- | --- | --- | --- |
| 未启用 Pinned | 30000000 | 4.51 s | — |
| Pinned 单分区 | 30000000 | 4.86 s | 0 |
| Pinned 两分区 | 30000000 | 5.34 s | 0（构建侧实际 1.5 GB，未达 4 GB） |
| Pinned 七分区尝试 | 15005278 | 4.90 s | 2（构建侧 1.5 GB） |

七分区尝试的结果只有一半，因为该计划未融合 GpuPreAgg；融合计划下两分区结果与未启用一致（此前 1.37 GB 内层的验证：6000000 行、149175000000）。

## 11. 重扫不可达

`gpu_join.c:2088` 对分区数有硬性检查：

```c
if (divisor > numGpuDevAttrs)
    elog(ERROR, "# of inner-hash-partitions (%d) is larger than GPUs (%d) ...");
```

分区数不能超过已校验 GPU 数。任务级重扫次数 $R_i=\lceil d_i/N_{\text{GPU}}\rceil$ 在 $d_i \le N_{\text{GPU}}$ 时恒为 1。因此本版本的宿主不会执行多趟重扫，离散重扫次数无法标定。

## 12. 结论




- 非 Pinned 的 GPU 路径正常；
- Pinned 路径可执行但结果错误，不能用于标定；
- 多趟与重扫次数仍无样本；
- 阶段 6 第 4、7 项不完整。
