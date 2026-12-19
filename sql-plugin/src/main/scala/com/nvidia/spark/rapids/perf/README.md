# History-backed planning heuristics

Planning decisions that learn from earlier runs. A heuristic reads history when a query plans
and records what the query did when it ends. If history is off, missing, stale or unusable, the
static decision is used unchanged; the two are never blended. The scan heuristic sizes scan
splits for GPU file readers: v1 file sources (catalog tables and path reads, including Delta),
Hive text tables, DSv2 file scans (Parquet, ORC, CSV, JSON, Avro), and Iceberg batch scans.

## Enabling

| Key | Default | Meaning |
|---|---|---|
| `spark.cudf.sql.history.metrics.provider` | `none` | any other value enables history-backed planning |
| `spark.cudf.sql.history.planningTimeoutMillis` | 100 | budget for one history lookup while planning |
| `spark.cudf.sql.history.declareTimeoutMillis` | 5000 | budget for declaring each metric family to the store |
| `spark.cudf.sql.history.scanSplit.enabled` | `false` | `true` turns on the scan split heuristic when a provider is set |
| `spark.cudf.sql.history.scanSplit.maxAgeDays` | 7 | how old a ratio may be; lookup only, capped at the store's 14 day retention |
| `spark.cudf.sql.history.scanSplit.minBytes` | 64 MiB | lower bound of a learned split |
| `spark.cudf.sql.history.scanSplit.maxBytes` | 4 GiB | upper bound of a learned split |

Planning only uses history once a provider store is actually installed. This package talks to
the history metrics API (`MetricStores.current()`) only; the driver plugin's
`HistoryMetricsManager` owns the provider.

## How scan splits are sized

- **Measure**: when a query ends, each scan records its decode-expansion ratio, GPU output batch
  bytes / on-disk bytes. It is recorded only if every planned split was read to the end; a split
  read more than once (task or stage retries) counts once.
- **Key**: three dimensions: `plan` and `literals`, the two parts of a `PlanKey` (the table name,
  else `path:` + the sorted root paths; the columns read; the shape of the filters with literals
  replaced by `?`; and the literals and resolved dynamic pruning keys), each stored as a 64-bit
  hash computed in place (no string is built), and `size`, `floor(log2(listedBytes))`.

  The key fails closed. It holds the filters that can change what the scan reads: those pushed
  to the reader, and those the file index uses to pick files (partition filters, dynamic pruning,
  and data filters unless the index is Spark's own, which ignores them; Delta's uses them). A
  scan gets no key, and no history, if one of them is not on an allowlist; a filter is never
  dropped while the rest is keyed. Other data filters run above the scan and are not keyed.
  - Pushed filters: comparisons, `In`, null checks, `And`, `Or`, `Not`, the string matches and
    constants.
  - File index filters: columns, literals, comparisons, `In` of literals, `InSet`, `And`, `Or`,
    `Not`, null checks, `StartsWith`, `EndsWith`, `Contains`, `Cast` (by type, time zone and mode), and
    dynamic pruning and scalar subqueries by their resolved values.
  - Values: numbers, strings, binary, decimals, booleans and intervals, in Spark's internal form
    without their type, so `1` and `1L`, or a `Date` and its day number, are the same.

  Known limitations:
  - A path read is keyed by its roots as written, so another spelling of the same data (a
    different partition directory, an expanded glob, a new file list) starts with no history.
  - DSv2 file scans are always keyed by path, so one table read through v1 and through DSv2 has
    two histories.

  An Iceberg scan's `plan` hash covers its table's UUID (the name is kept for the log), the
  columns read and the shape of its Iceberg filters, pushed and runtime; `literals` covers their
  values. Reads of a table's snapshots, branches and tags (time travel) share its history: only
  the split size depends on it, and the `size` bucket keeps a much smaller or larger one from
  steering the current read.
- **Decide**: one call to the store with three queries, each for the newest reading at most
  `maxAgeDays` (default 7) old with the same plan, closest first: exact (the same literals and
  size), near (the same literals, a neighbouring size), related (any literals, the same or a
  neighbouring size). The first that finds a reading gives the ratio, which sets
  `split = targetBatchBytes / ratio`, clamped to `[minBytes, min(maxBytes, listedBytes / minPartitionNum)]`
  (defaults 64 MiB and 4 GiB). If `listedBytes / minPartitionNum` is below `minBytes`, the scan
  keeps Spark's split (an Iceberg scan, Iceberg's).
- **minPartitionNum**: resolved as Spark does for file scans: `spark.sql.files.minPartitionNum`,
  else `spark.sql.leafNodeDefaultParallelism`, else the SparkContext's default parallelism (the
  cores registered when the query plans, if nothing is configured), for Iceberg scans too. Like
  an explicit split size (a `split-size` read option or, on Iceberg 1.12+,
  `spark.sql.iceberg.read.split-size`), a learned split is not held to the parallelism Iceberg's
  adaptive split size aims for (by
  default at least `spark.sql.shuffle.partitions`).

| Step | Where |
|---|---|
| decide / observe (v1) | `GpuFileSourceScanExec.createNonBucketedReadRDD` / `internalDoExecuteColumnar` |
| decide / observe (Hive text) | `GpuHiveTableScanExec.createReadRDDForDirectories` / `internalDoExecuteColumnar` |
| decide / observe (DSv2) | `HistorySizedFileScan.partitions` / `GpuBatchScanExec.internalDoExecuteColumnar` (`registerForExecution`) |
| decide / observe (Iceberg) | `GpuSparkBatch.planInputPartitions` (regroups Iceberg's planned tasks) / `GpuReaderFactory` |

The v1, Hive, DSv2 and Iceberg scans register every time the exec runs, so each query that runs
is recorded. A plan that is executed again is recorded again before Spark 4.0; from 4.0 Spark keeps
an executed plan's RDD, so running the same Dataset again records it once. An Iceberg scan
registers its newest planning, since runtime filtering re-plans it. Iceberg's own groups are kept, and nothing is recorded, for scans other
than batch query scans (copy-on-write rewrites, changelog and staged scans), metadata tables,
partition-key grouping, and scans with delete files (merge-on-read, deletion vectors). A
`split-size` read option also keeps Iceberg's groups, but the scan is still recorded.

Only a `split-size` option on the read itself keeps Iceberg's split. History replaces the split
that comes from the session conf `spark.sql.iceberg.read.split-size` (Iceberg 1.12+), the table
property `read.split.target-size`, or adaptive sizing turned off
(`read.split.adaptive-size.enabled=false`,
or `spark.sql.iceberg.read.adaptive-split-size.enabled=false` on Iceberg 1.11): these set a
default for every read, and `spark.rapids.sql.history.scanSplit.enabled` turns history on or off.
Unlike Iceberg, which only shrinks its configured split, history can grow it: a learned split
can exceed `read.split.target-size`, up to `maxBytes`.
With `RapidsSparkCatalog`, the `spark.rapids.iceberg.*-setting.read-split-target-size` confs reach
Iceberg as that read option, so they keep Iceberg's split.

Driver log lines, kept stable for tooling:

```
scan.split: <k> match=<exact|near|related> ratio=<r> targetBatch=<b> rawSplit=<s>
scan.split: <k> listed=<l> -> split=<n> bytes
scan.split: <k> listed=<l> -> spark default
scan.split: <k> not recorded: <reason>
scan.split: not recorded: the scan has no key
```

`<k>` is `<table or last path segment> literals=<v> size=<z> plan=<p> lit=<q>`, with `<p>` and `<q>`
the two hashes in 16 hex digits and `<v>` the literals, capped. At DEBUG, each key is also logged
with its readable text (source, columns, filter shapes, literals; each part capped):
`scan.split: key plan=<p> literals=<q> <text>`.

Store errors are logged once per JVM per reason and the decision falls back to static.

## Shuffle estimates

With a provider installed, `ShuffleHistory` fingerprints the canonical logical producer and
normalized partitioning (including fan-out) together. Only the 128-bit digest is stored.
At SQL execution end it records bytes written, largest / mean reducer size (including empty
reducers, from Spark map output statistics) and the largest successful map task RMM footprint.
Only `ShuffleHistory.estimates` requests a lookup. The three readings and their checksum must
agree within one timestamp in the last seven days, or it returns the static inputs. No routing
or sizing decision consumes these estimates yet, so transitions record without reading.

## Adding a heuristic

Code layers: `HistoryMetric` (family contract) -> `MetricHistory` (store access, `HistoryPolicy`)
-> `HistoryHeuristic` (decide/observe cycle), driven by `ExecutionEndCallbacks` (runs the
callbacks of a query when it ends) and `HistoryLifecycle` (start, activate, stop).

1. Define the family: `object X extends HistoryMetric`, with a permanent `id` and `name` and its
   `dimensions`, up to eight named, typed ones, with a value for each in the key. The
   plugin gives every registered family to the history provider as its catalog
   (`HistoryHeuristics.catalog`), which admits only those ids. An id or name is never reused or
   changed, because stored observations are keyed by the id. A clash between two families makes
   building the catalog fail, which leaves history off.
2. Write the heuristic as `ScanSplitHeuristic` is written (key, static decision, formula, bounds,
   observation, and `enabled`, which reads its own `spark.cudf.sql.history.<name>.enabled`
   switch) as a singleton over `MetricStores.current()`, and add it to the list in
   `HistoryHeuristics`.
3. Consult history and register observations at the planning site.
