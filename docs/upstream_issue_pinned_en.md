# Pinned inner buffer fails with CUDA_ERROR_ASSERT in kern_buffer_reconstruction

## Summary

Enabling `pg_strom.pinned_inner_buffer_threshold` for a multi-table hash join makes the query fail with `CUDA_ERROR_ASSERT`. The device assertion is raised in `kern_buffer_reconstruction`, which requires both source and destination buffers to be in HASH format.

## Environment

- PostgreSQL 17.11 (conda-forge)
- PG-Strom 6.2.0, built from the GitHub master tarball downloaded on 2026-11-17, unmodified
- CUDA 12.8.93
- NVIDIA driver 580.178.04
- NVIDIA RTX 4090 48GB
- Linux x86_64
- TPC-H SF1

## Steps to reproduce

```bash
curl -L -o /tmp/pgstrom-master.tar.gz \
  https://github.com/heterodb/pg-strom/archive/refs/heads/master.tar.gz
mkdir -p /home/xsy/GGQO/pg-strom-upstream
tar -xzf /tmp/pgstrom-master.tar.gz -C /home/xsy/GGQO/pg-strom-upstream --strip-components=1
cd /home/xsy/GGQO/pg-strom-upstream
make -C src CC=/usr/bin/gcc CXX=/usr/bin/g++ \
  CUDA_PATH=/home/xsy/.conda/envs/ggqo \
  CXXFLAGS="-O2 -fPIC -std=c++20 -fvisibility=hidden" \
  PG_CONFIG=/home/xsy/.conda/envs/ggqo/bin/pg_config -j32
make -C src install
```

Restart PostgreSQL, then run TPC-H Q10 (without the trailing semicolon) with:

```sql
SET pg_strom.pinned_inner_buffer_threshold = '1MB';
EXPLAIN (ANALYZE, VERBOSE) <tpch-10.sql>;
```

## Expected result

The pinned inner buffer is built, partitioned rescan runs, and the query returns 20 rows.

## Actual result

```text
ERROR:  gpu_service.c:1984  failed on cuStreamSynchronize: CUDA_ERROR_ASSERT
```

Device assertion:

```text
cuda_gpujoin.cu:27: void kern_buffer_reconstruction(kern_data_store *, const kern_data_store *):
block: [38,0,0], thread: [414,0,0]
Assertion `kds_dst->format == KDS_FORMAT_HASH && kds_src->format == KDS_FORMAT_HASH' failed.
```

Cleanup call:

```text
(gpu_service.c:1587) failed on cuMemFree(0x727b26001000): CUDA_ERROR_ASSERT
```

With the default threshold (64 MB) the same query succeeds.

## Additional observation

On the same host, printing the formats on the device shows:

```text
dst=1 src=104(h)
```

The source is HASH; the destination header is not initialized to HASH. After forcing the destination format to HASH in the service, the assertion disappears, but the query returns 0 rows, so the reconstructed buffer is not consumed correctly.

## Possible directions

1. Support row-format buffers in `kern_buffer_reconstruction`.
2. Avoid selecting the pinned path when the inner result is in row format.
3. Use the partitioned path for multi-chunk inner buffers, or share the reconstructed buffer with the consumer.

## Reproduction script

`scripts/repro_pinned_upstream.sh` runs the query against an installed upstream build and collects the logs above.
