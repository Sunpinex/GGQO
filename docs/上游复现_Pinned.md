# 上游 PG-Strom Pinned 内层缓冲复现

> 日期：2026-11-17
> 结论：上游 master 源码在启用 Pinned 内层缓冲后触发 CUDA 断言，查询失败。

## 1. 环境

| 项 | 值 |
| --- | --- |
| PostgreSQL | 17.11（conda-forge） |
| PG-Strom | 6.2.0（GitHub master 快照） |
| CUDA | 12.8.93 |
| 驱动 | 580.178.04 |
| GPU | NVIDIA RTX 4090 48GB |
| 操作系统 | Linux x86_64 |
| 数据 | TPC-H SF1 |

源码取自 `https://github.com/heterodb/pg-strom/archive/refs/heads/master.tar.gz`，下载日期 2026-11-17，未做任何修改。

## 2. 复现步骤

```bash
# 1. 取上游源码
curl -L -o /tmp/pgstrom-master.tar.gz \
  https://github.com/heterodb/pg-strom/archive/refs/heads/master.tar.gz
mkdir -p /home/xsy/GGQO/pg-strom-upstream
tar -xzf /tmp/pgstrom-master.tar.gz -C /home/xsy/GGQO/pg-strom-upstream --strip-components=1

# 2. 构建
cd /home/xsy/GGQO/pg-strom-upstream
make -C src CC=/usr/bin/gcc CXX=/usr/bin/g++ \
  CUDA_PATH=/home/xsy/.conda/envs/ggqo \
  CXXFLAGS="-O2 -fPIC -std=c++20 -fvisibility=hidden" \
  PG_CONFIG=/home/xsy/.conda/envs/ggqo/bin/pg_config -j32
make -C src install

# 3. 重启数据库后执行
psql -p 5433 -d tpch -X \
  -c "SET pg_strom.pinned_inner_buffer_threshold='1MB';" \
  -c "EXPLAIN (ANALYZE, VERBOSE) <tpch-10.sql 去掉末尾分号>"
```

## 3. 期望与实际

期望：Pinned 内层缓冲启用，按分区完成多趟重扫，查询返回 20 行。

实际：查询报错，后端收到 `CUDA_ERROR_ASSERT`。

```text
ERROR:  gpu_service.c:1984  failed on cuStreamSynchronize: CUDA_ERROR_ASSERT
```

## 4. 设备断言原文

```text
cuda_gpujoin.cu:27: void kern_buffer_reconstruction(kern_data_store *, const kern_data_store *):
block: [38,0,0], thread: [414,0,0]
Assertion `kds_dst->format == KDS_FORMAT_HASH && kds_src->format == KDS_FORMAT_HASH' failed.
```

同一时刻的清理调用：

```text
(gpu_service.c:1587) failed on cuMemFree(0x727b26001000): CUDA_ERROR_ASSERT
```

## 5. 触发条件

- `pg_strom.pinned_inner_buffer_threshold` 大于 0；
- 内层缓冲字节数超过阈值；
- 内层缓冲的源数据块数大于 1，进入 `__setupGpuJoinPinnedInnerBufferReconstruct`；
- 查询为多表哈希连接，例如 TPC-H Q10，内层为 15 万行的 `customer`，缓冲约 71 MB、块数 2。

阈值 64 MB 时不触发该路径，查询正常。

## 6. 分析

`kern_buffer_reconstruction` 只接受 HASH 格式的源与目标。实际内层结果由哈希连接子计划产生，源块格式为行格式，断言在设备端失败。

在同一宿主上加入设备端格式打印后可见：

```text
dst=1 src=104(h)
```

源格式为 HASH，目标头格式未正确初始化；在服务端显式设置目标格式后，断言消失，但查询返回 0 行，说明重建后的缓冲没有被消费端正确使用。

## 7. 可能修复方向

1. 重建内核支持行格式，并按行格式写回行索引；
2. 规划器在行格式内层上不选择 Pinned 路径；
3. 多块内层改用分区路径，或让重建目标与消费端共享同一缓冲。

## 8. 复现脚本

`scripts/repro_pinned_upstream.sh` 在已安装上游构建的实例上执行上述查询并收集日志。
