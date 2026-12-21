# GsmWriteBench results

Write-path throughput of the GSM store measured with `GsmWriteBench` (`bench/run-write-bench.sh`),
built for Spark 3.5.7 with cudf-spark-jni cuda12.

## Host

| item | value |
|---|---|
| CPU | 2 x AMD EPYC 9354 (32 cores, 64 threads each), 2 NUMA nodes |
| CPUs used | NUMA node 1 only: 32 cores / 64 threads (`numactl --cpunodebind=1 --membind=1`) |
| Memory | 503 GiB total, 252 GiB on node 1; the bench allocates on node 1 only |
| GPU | 1 x NVIDIA H100 NVL (94 GiB), PCIe gen5 x16, attached to NUMA node 1 |
| Disks | 8 x Micron 7450 NVMe 1.92 TB, ext4, one bench dir per drive; 4 drives on NUMA node 0, 4 on node 1 |
| OS / JVM | Linux 6.5, OpenJDK 17.0.15 |

## Configuration

| setting | value |
|---|---|
| Run | `seconds=30`: start maps for 30 s, then wait for every started map to finish |
| Threads | 8 ingest (writer) threads, 16, 32 or 64 compressor threads (`codecCompressThreads`), 128 drain threads |
| Compress group size | default (`max(2, compressor threads / 4)` partitions per task); `compress.groupSize=1` in the 64-thread silesia runs, see below |
| Codecs | `zstd` (level 1), `lz4` (32 KiB lz4 blocks within each codec call) |
| JVM heap | `-Xmx8g` |
| Pinned pool / ingest budget | 2 GiB (`pinnedPoolSize=2g`, `ingestBudgetBytes=2g`) |
| Compressed block cache | 1, 2, 4 or 8 GiB (`maxCompressedCachedMB`) |
| Disk writes | O_DIRECT (`diskSink.directIO=true`), written straight from the pool buffers without a staging copy (`diskSink.directIOZeroCopy=true`), one drain queue per `.cdata` file (`diskSink.perFileQueue=true`) |
| Maps | `batches=4`, `seal=sealMap`, removed once sealed |

## Datasets

| dataset | data | map shape | bytes per codec call |
|---|---|---|---|
| synthetic | every 4 KiB: one third zero bytes, then random bytes (`zeroFrac=0.333`) | `parts=200 partKB=1024` (0.21 GB per map) | 256 KiB |
| silesia | `silesia.tar` (211,957,760 B), `corpus=` | `parts=13 partKB=16384` (0.22 GB per map) | 4 MiB, as `lzbench -b4096` |

With `corpus=`, writer w's device buffer holds the batch-sized slice of the file starting at byte
w x batch size, wrapping at the end of the file; every map from that writer copies the same slice.

Columns:
- raw GB/s: raw bytes of all maps / time until every map is sealed (compressed).
- on-disk compressed GB/s: compressed bytes / time until every block is written, fsynced and removed.
- device GB/s: bytes written to the 8 devices (`/proc/diskstats`) / the same time.
- drive util %: mean per-drive `%util` from `iostat -x 1`, over active seconds 8-30 of the run, for 7 of the
  8 drives (the sampler did not record the eighth).
- compressed/raw: total compressed bytes / total raw bytes.

Every value is the mean of 2 runs. All 80 runs exited 0 with no error lines.

## Results: synthetic

| codec | compressor threads | cache GiB | raw GB/s | on-disk compressed GB/s | device GB/s | drive util % | compressed/raw |
|---|---|---|---|---|---|---|---|
| zstd | 16 | 1 | 16.73 | 11.23 | 11.57 | 62 | 0.672 |
| zstd | 16 | 2 | 16.69 | 11.20 | 11.54 | 61 | 0.672 |
| zstd | 16 | 4 | 16.77 | 11.25 | 11.59 | 62 | 0.672 |
| zstd | 16 | 8 | 16.69 | 11.20 | 11.54 | 61 | 0.672 |
| zstd | 32 | 1 | 25.42 | 17.04 | 17.54 | 89 | 0.672 |
| zstd | 32 | 2 | 25.30 | 16.96 | 17.46 | 90 | 0.672 |
| zstd | 32 | 4 | 24.57 | 16.47 | 16.96 | 90 | 0.672 |
| zstd | 32 | 8 | 23.53 | 15.68 | 16.16 | 88 | 0.672 |
| lz4 | 16 | 1 | 24.89 | 16.67 | 17.15 | 92 | 0.673 |
| lz4 | 16 | 2 | 23.40 | 15.50 | 15.96 | 92 | 0.673 |
| lz4 | 16 | 4 | 22.34 | 14.78 | 15.22 | 88 | 0.673 |
| lz4 | 16 | 8 | 23.66 | 15.52 | 15.99 | 91 | 0.673 |
| lz4 | 32 | 1 | 23.25 | 15.59 | 16.02 | 90 | 0.673 |
| lz4 | 32 | 2 | 24.07 | 16.10 | 16.57 | 92 | 0.673 |
| lz4 | 32 | 4 | 23.13 | 15.41 | 15.86 | 90 | 0.673 |
| lz4 | 32 | 8 | 23.25 | 15.38 | 15.84 | 90 | 0.673 |

## Results: silesia

| codec | compressor threads | cache GiB | raw GB/s | on-disk compressed GB/s | device GB/s | drive util % | compressed/raw |
|---|---|---|---|---|---|---|---|
| zstd | 16 | 1 | 8.18 | 2.85 | 2.92 | 31 | 0.349 |
| zstd | 16 | 2 | 8.41 | 2.85 | 2.90 | 31 | 0.338 |
| zstd | 16 | 4 | 7.24 | 2.71 | 2.76 | 27 | 0.374 |
| zstd | 16 | 8 | 8.20 | 2.73 | 2.78 | 30 | 0.333 |
| zstd | 32 | 1 | 14.97 | 5.33 | 5.40 | 43 | 0.356 |
| zstd | 32 | 2 | 15.03 | 5.31 | 5.38 | 42 | 0.354 |
| zstd | 32 | 4 | 15.02 | 5.31 | 5.38 | 42 | 0.354 |
| zstd | 32 | 8 | 15.01 | 5.33 | 5.40 | 42 | 0.355 |
| lz4 | 16 | 1 | 9.87 | 5.00 | 5.06 | 42 | 0.507 |
| lz4 | 16 | 2 | 10.54 | 4.87 | 4.94 | 46 | 0.462 |
| lz4 | 16 | 4 | 9.35 | 4.79 | 4.86 | 38 | 0.513 |
| lz4 | 16 | 8 | 9.91 | 5.38 | 5.45 | 41 | 0.543 |
| lz4 | 32 | 1 | 19.34 | 9.82 | 9.91 | 61 | 0.509 |
| lz4 | 32 | 2 | 19.34 | 9.87 | 9.95 | 61 | 0.510 |
| lz4 | 32 | 4 | 19.32 | 9.81 | 9.89 | 60 | 0.508 |
| lz4 | 32 | 8 | 19.24 | 9.80 | 9.88 | 61 | 0.510 |
| zstd | 64 | 1 | 17.92 | 6.34 | 6.42 | 56 | 0.354 |
| zstd | 64 | 2 | 17.86 | 6.33 | 6.40 | 56 | 0.354 |
| zstd | 64 | 4 | 17.87 | 6.36 | 6.43 | 56 | 0.356 |
| zstd | 64 | 8 | 17.93 | 6.36 | 6.43 | 56 | 0.355 |
| lz4 | 64 | 1 | 24.05 | 12.27 | 12.37 | 72 | 0.511 |
| lz4 | 64 | 2 | 24.02 | 12.26 | 12.36 | 72 | 0.511 |
| lz4 | 64 | 4 | 24.09 | 12.27 | 12.37 | 72 | 0.510 |
| lz4 | 64 | 8 | 24.10 | 12.28 | 12.37 | 72 | 0.510 |

### Compress group size in the 64-thread silesia runs

`spark.cudf.gsm.compress.groupSize` is the number of partitions one compression task handles. Each
batch is split into ceil(partitions / groupSize) tasks on the compressor pool, and one thread
compresses a task's partitions in sequence (`GsmPartitionGroupedCompressor.submit`). A batch's ingest
slab is released when all of its tasks finish. The default is `max(2, compressor threads / 4)`.

The silesia map has 13 partitions. With the default at 64 threads (16 partitions per task) every batch
is one task, and the 2 GiB ingest budget holds about 39 batches of 52 MiB, so at most about 39 of the
64 compressor threads have work. Measured with the default: 14.57-14.64 GB/s raw (zstd), compressor
threads running in 60% of samples, writers waiting on the ingest budget for 28.8 of 30 s.
With `compress.groupSize=1` (13 tasks per batch) the compressor threads run in 99.5% of samples; the
64-thread rows above use it. The synthetic map (200 partitions) gets 25 tasks per batch at 32 threads
with the default.

## Peak process RSS by compressed block cache size

| cache GiB | synthetic MiB | silesia MiB |
|---|---|---|
| 1 | 4804-4944 | 4217-5127 |
| 2 | 5813-5969 | 5248-6129 |
| 4 | 7878-7993 | 7277-8187 |
| 8 | 11974-12129 | 11392-12281 |
