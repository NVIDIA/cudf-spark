# `.cdata` file format

A `.cdata` file holds the compressed partitions of one batch of one map output. The GSM store
writes it; nothing else in the file describes its contents. The block offsets and lengths live
in the store's memory (`MapOutputBatch`).

## Name and location

```
shuffle_<shuffleId>_<mapId>_b<batchIndex>.cdata
```

- `shuffleId`, `mapId`: the Spark shuffle and map ids of the map output.
- `batchIndex`: the batch within that map output. One batch is one ingested host slab
  (`GsmMapOutputStore.beginBatch(..., batchIndex, isFinalBatch, ...)`); a map output with
  several batches has one file per batch.
- `mapId` is Spark's task attempt id, so each attempt of a map writes its own files. GSM does
  not support `spark.shuffle.useOldFetchProtocol=true`, where the mapId is the partition id and
  attempts of a map would write the same names.

The directory is the one the executor's Spark `DiskBlockManager` would use for that file name
(`GsmFileManager.partFileCompressedBatch`):

- local mode: the executor's `DiskBlockManager.getFile(name)`;
- otherwise: `ExecutorDiskUtils.getFilePath(localDirs, spark.diskStore.subDirectories, name)` over
  the dirs the executor registered, i.e. `<localDir>/<2-hex-digit subdir>/<name>`.

## Restart

The file is not self-describing. The block offsets and lengths live only in the store's memory
(`MapOutputBatch`), and the codec is not recorded in the file. The executors' dir registrations
(`GsmFileManager`) are also memory-only. So GSM output does not survive a restart of GSM
(the NodeManager in YARN mode, the executor in local mode): the files stay on disk but cannot be
served, reducers get a fetch failure, and Spark recomputes the maps.

This differs from Spark's YARN external shuffle service. With YARN work-preserving NodeManager
restart enabled, that service keeps the executor registrations and app secrets in a LevelDB or
RocksDB under the NodeManager's recovery path, reloads them at start, and serves the map output
from disk, because each map's `.data` and `.index` files describe themselves. GSM has neither
the index nor the persisted registrations.

## Contents

The file is a sequence of group appends. Each append holds the compressed blocks of one
partition group, back to back. There is no file header, index or trailer.

Buffered writes (`spark.cudf.gsm.diskSink.directIO=false`, the default) leave nothing between
appends:

```
offset 0                                                         file length
| block(p_a) | block(p_b) | block(p_c) | block(p_d) | ...         |
  `---- group 1 append ---' `-- group 2 append -- ...
```

With `directIO=true` each append is padded with zero bytes to a multiple of 4096
(`GsmDiskSink.DIRECT_ALIGN`), so every append starts at a multiple of 4096 and the file length is
a multiple of 4096:

```
| block(p_a) | block(p_b) | 0-pad | block(p_c) | block(p_d) | 0-pad | ...
  ^ 0                              ^ multiple of 4096
```

The padding is never read: readers use the recorded block offsets and lengths.

- Each block is the whole compressed form of one partition's raw bytes
  (`[partitionOffsetsInBatch[p], partitionOffsetsInBatch[p+1])` of the slab), produced by one
  codec call (`GsmPartitionGroupedCompressor.compressPartitionExactly`).
- An empty partition (raw length 0, or `hasRows[p] == false`) has no block. Its recorded offset
  is 0 and its length 0.
- Blocks are not in partition order. Partitions are compressed in groups of
  `spark.cudf.gsm.compress.groupSize` (default `max(2, compressThreads / 4)`); each group is
  appended as one unit (`GsmDiskSink.appendGroup`), in partition order within the group.
  Groups are appended in the order their drains run: with the default FIFO drain pool that is
  the order in which drain threads take the file's lock; with
  `spark.cudf.gsm.diskSink.perFileQueue=true` a file's drains run one at a time in the order
  they were submitted (`GsmDiskSink.enqueue`).
- Appends to one file are serialized under a per-file lock; each append starts at the file's
  next offset (`OpenFile.nextOffset`), which advances by the append's length (padded length
  with `directIO`), so appends never overlap.

### Block encoding

The codec is `spark.cudf.gsm.compress.algo` (`GsmConf.compressAlgo`, default `lz4`). GSM does
not read Spark's codec settings. Spark's reader decompresses the blocks with its own shuffle codec,
so the two must be configured to match; the file does not record which codec wrote it.

| Codec | Block bytes |
|---|---|
| `none` | the raw partition bytes |
| `lz4` | an lz4-java `LZ4BlockOutputStream` stream (below) |
| `zstd` | one zstd frame (`ZstdCompressCtx.compressDirectByteBuffer`), level `spark.cudf.gsm.compress.zstdLevel` (default 1) |

lz4 (`GsmLz4Codec`): the raw bytes are cut into chunks of `spark.cudf.gsm.compress.lz4BlockSize`
(default 32 KiB). Each chunk is a 21-byte header followed by its payload, and the stream ends
with a header-only end mark. Integers are little-endian.

| Field | Bytes | Value |
|---|---|---|
| magic | 8 | `LZ4Block` |
| token | 1 | method \| level. method `0x20` = LZ4, `0x10` = RAW (stored, used when LZ4 does not shrink the chunk); level = `max(0, ceil(log2(blockSize)) - 10)` |
| compressedLen | 4 | payload length |
| originalLen | 4 | chunk length before compression |
| checksum | 4 | xxHash32 of the original chunk, seed `LZ4BlockOutputStream.DEFAULT_SEED`, low 28 bits |
| payload | compressedLen | LZ4 block, or the chunk itself for RAW |

End mark: a header with method RAW, compressedLen 0, originalLen 0, checksum 0.

## Metadata kept in memory

Per partition `p`, `MapOutputBatch` holds:

| Field | Meaning |
|---|---|
| `compressedFileOffsets[p]` | offset of `p`'s block in the file; `-1` (`NOT_ON_DISK`) until its group's drain finishes; 0 for an empty partition |
| `compressedLen(p)` | block length in bytes (the length of `p`'s `CompressedMemSlot`, kept after eviction) |
| `partitionRawLengths[p]` | raw length, which the reader uses to size decompression |

After a group's append, `publishOnDisk` sets the offsets of its blocks: the first block's offset
is the append position, and each next one adds the previous block's length (padding comes only
after the group's last block). Partition `p` is
readable from the file once `compressedFileOffsets[p] >= 0`. Reading block `p` is reading
`compressedLen(p)` bytes at `compressedFileOffsets[p]`.

The file cannot be decoded without this metadata: block boundaries and partition ids are not
written to the file. When the process that wrote a file goes away, the file is unreadable.

## Lifecycle

1. Created by the first group drain of the batch (`FileChannel.open(CREATE, WRITE)`, plus
   `ExtendedOpenOption.DIRECT` with `directIO`; on a JDK without it the sink logs a warning and
   writes buffered, unpadded); the channel stays open for later appends.
2. Appended by each group drain (positional writes, one per block).
3. At batch finalize, if any drain wrote to the file: `force(false)` (fdatasync) and close
   (`GsmDiskSink.forceIfExists`). Blocks are served from the page cache before that.
4. Unlinked when the map's last reference is released (`MapOutput.cleanupFiles`, via
   `GsmFileManager.unlinkCdataFiles`). In-flight batches hold a reference, so a file is not
   unlinked while a drain may still write it. After the app is removed, the store leaves the
   files to the directories' owner (YARN appcache cleanup, or the local-mode `DiskBlockManager`).

With `spark.cudf.gsm.diskSink.disabled=true` no `.cdata` file is written; blocks stay in the
compressed-memory pool only.

## Limits

- A partition's raw span must fit in 2 GiB; a larger one fails the batch
  (`compressPartitionExactly`), as do the codecs' maximum compressed lengths above
  `Integer.MAX_VALUE`.
- A compressed block is at most 2 GiB (`CompressedMemSlot.length` is an `int`). With `directIO` one
  group append, padded, must also fit below 2 GiB (`GsmDiskSink.stageDirect`).
