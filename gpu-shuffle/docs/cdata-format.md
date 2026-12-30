# `.cdata` file format

A `.cdata` file holds compressed blocks of one map output. The file has no header, index or
trailer: a block is read with an offset and length the writer keeps in memory.

## Name and location

```
shuffle_<shuffleId>_<mapId>_b<batchIndex>.cdata
```

- `shuffleId`, `mapId`: the Spark shuffle and map ids. `mapId` is Spark's task attempt id, so
  each attempt of a map writes its own files. GSM does not support
  `spark.shuffle.useOldFetchProtocol=true`, where the mapId is the partition id.
- `batchIndex`: the batch within the map output; a map output with several batches has one file
  per batch.

The file is at the path the executor's Spark `DiskBlockManager` would use for that name:
`ExecutorDiskUtils.getFilePath(localDirs, spark.diskStore.subDirectories, name)` over the dirs
the executor registered (`GsmFileManager.registerExecutorDirs`), i.e.
`<localDir>/<2-hex-digit subdir>/<name>`.

## Contents

The file is a sequence of group appends (`GsmDiskSink.submitAppend`). Each append writes the
blocks of one group back to back, in the order given, at the file's next offset. Appends to one
file are serialized under a per-file lock, so they never overlap.

Padding depends on the write mode. Padding is never read. With `directIO` it is zeros; with
zeroCopy it is whatever the block's buffer holds past the block.

| Mode | Layout of one append |
|---|---|
| buffered (default) | `b1 b2 b3`, no padding |
| `directIO` | `b1 b2 b3 pad`: the group is copied into one aligned buffer and padded to 4096 |
| `directIO` with zeroCopy | `b1 pad b2 pad b3 pad`: each block is written from its own aligned buffer, padded to 4096 |

With `directIO` every append starts at a multiple of 4096. On a JDK without
`ExtendedOpenOption.DIRECT` the sink writes buffered.

Blocks of one group are in the order the group lists them. Groups are in the order their appends
run:

- FIFO drain pool (default): the order in which drain threads take the file's lock.
- `spark.cudf.gsm.diskSink.perFileQueue=true`: a file's appends run one at a time in the order
  they were submitted.

## Reading a block

Each append reports the offset of its first block (`DrainListener.onWritten`). Block `i` of the
group is at that offset plus the file lengths of blocks `0..i-1`, where a block's file length is
its length padded to 4096 with zeroCopy and its length otherwise. A block is read as its length
in bytes at its offset. Neither offsets nor lengths are stored in the file.
