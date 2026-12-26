---
layout: page
title: Compatibility
nav_order: 5
---

# NVIDIA cuDF plugin for Apache Spark Compatibility with Apache Spark

The SQL plugin tries to produce results that are bit for bit identical with Apache Spark.  There are
a number of cases where there are some differences. In some cases operators that produce different
results are off by default, and you can look at the [configs](configs.md) for more information on
how to enable them.  In many cases we felt that enabling the incompatibility by default was worth
the performance gain. All of those operators can be disabled through configs if it becomes a
problem. Please also look at the current list of
[bugs](https://github.com/NVIDIA/cudf-spark/issues?q=is%3Aopen+is%3Aissue+label%3Abug) which are
typically incompatibilities that we have not yet addressed.

## Ordering of Output

There are some operators where Spark does not guarantee the order of the output.
These are typically things like aggregates and joins that may use a hash to distribute the work
load among downstream tasks. In these cases the plugin does not guarantee that it will
produce the same output order that Spark does. In cases such as an `order by` operation
where the ordering is explicit the plugin will produce an ordering that is compatible with
Spark's guarantee. It may not be 100% identical if the ordering is ambiguous.

In versions of Spark prior to 3.1.0 `-0.0` is always < `0.0` but in 3.1.0 and above this is
not true for sorting. For all versions of the plugin `-0.0` == `0.0` for sorting.

Spark's sorting is typically a [stable](https://en.wikipedia.org/wiki/Sorting_algorithm#Stability)
sort. Sort stability cannot be guaranteed in distributed work loads because the order in which
upstream data arrives to a task is not guaranteed. Sort stability is only
guaranteed in one situation which is reading and sorting data from a file using a single
task/partition. The cuDF plugin does an unstable
[out of core](https://en.wikipedia.org/wiki/External_memory_algorithm) sort by default. This
simply means that the sort algorithm allows for spilling parts of the data if it is larger than
can fit in the GPU's memory, but it does not guarantee ordering of rows when the ordering of the
keys is ambiguous. If you do rely on a stable sort in your processing you can request this by
setting [spark.cudf.sql.stableSort.enabled](additional-functionality/advanced_configs.md#sql.stableSort.enabled) to `true` and
cuDF will try to sort all the data for a given task/partition at once on the GPU. This may change
in the future to allow for a spillable stable sort.

## Round-robin Shuffle Recovery

A GPU round-robin exchange with more than one output partition, as used by `repartition(n)` and by
Delta Lake optimized writes to unpartitioned tables, assigns rows by their position in a GPU batch.
A rerun can cut batches differently, so Spark treats the exchange and stages that read it as
indeterminate. This also affects a hash exchange downstream of the round-robin exchange.

The map stage can retry a failure in its own input before any reader stage has been submitted.
Once a stage that reads the shuffle has started, rerunning that part of the query plan could mix rows
from different attempts. This remains true after an individual job ends: `take` and
`toLocalIterator` can retain partial results across jobs, including results from cached intermediate
output. The query plan therefore keeps its reader history until it is discarded. Even a later,
independent action fails if it must recompute that shuffle after its output is lost. Intact
shuffle output can still be reused. The query fails rather than return missing or duplicated rows,
including when a result from the old attempt arrives late. The error contains one of these messages:

- `Cannot retry a GPU round-robin shuffle`, from the plugin.
- `A shuffle map stage with indeterminate output was failed and retried`, from Spark.
- `Task with indeterminate results from old attempt succeeded`, from Spark 4.2.

Rerun with a new DataFrame, unpersisting a cached one first. Checkpointing before the repartition
does not avoid the failure, and neither does
`spark.sql.execution.sortBeforeRepartition`. To avoid GPU round-robin recovery restrictions, set
[`spark.cudf.sql.partitioning.RoundRobinPartitioning`](additional-functionality/advanced_configs.md#sql.partitioning.RoundRobinPartitioning)
to `false` to run the exchange on the CPU. A query that calls `repartition(n)` can instead
repartition by columns with `repartition(n, cols)`. Splitting and retrying a batch within the
original map attempt remains supported.

## Floating Point

For most basic floating-point operations like addition, subtraction, multiplication, and division
the plugin will produce a bit for bit identical result as Spark does. For other functions like
`sin`, `cos`, etc. the output may be different, but within the rounding error inherent in
floating-point calculations. The ordering of operations to calculate the value may differ between the
underlying JVM implementation used by the CPU and the C++ standard library implementation used by
the GPU.

For `FLOAT` and `DOUBLE` inputs, `round` and `bround` with a literal scale of zero (including an
omitted scale) are compatible with Spark and run on the GPU even when
[`spark.cudf.sql.incompatibleOps.enabled`](additional-functionality/advanced_configs.md#sql.incompatibleOps.enabled)
is `false`. `round` uses `HALF_UP` rounding and `bround` uses `HALF_EVEN` rounding; both normalize
negative zero to positive zero.

At nonzero scales, GPU execution of floating-point `round` and `bround` requires
`spark.cudf.sql.incompatibleOps.enabled=true`. Their results can be off by more because they can
enlarge the difference. This happens in cases where a binary floating-point representation cannot exactly
capture a decimal value. For example `1.025` cannot exactly be represented and ends up being closer
to `1.02499`. The Spark implementation of `round` converts it first to a decimal value with complex
logic to make it `1.025` and then does the rounding.  This results in `round(1.025, 2)` under pure
Spark getting a value of `1.03` but under the cuDF plugin it produces `1.02`. As a side note
Python will produce `1.02`, Java does not have the ability to do a round like this built in, but if
you do the simple operation of `Math.round(1.025 * 100.0)/100.0` you also get `1.02`.

For the `degrees` functions, Spark's implementation relies on Java JDK's built-in functions
`Math.toDegrees`. It is `angrad * 180.0 / PI` in Java 8 while `angrad * (180d / PI)` in Java 9+. So
their results will differ depending on the JDK runtime versions when considering overflow. The cuDF plugin follows the behavior of Java 9+. Therefore, with JDK 8 or below, the `degrees` on GPU will not overflow on some very large numbers while the CPU version does.

For aggregations the underlying implementation is doing the aggregations in parallel and due to race
conditions within the computation itself the result may not be the same each time the query is
run. This is inherent in how the plugin speeds up the calculations and cannot be "fixed." If a query
joins on a floating point value, which is not wise to do anyways, and the value is the result of a
floating point aggregation then the join may fail to work properly with the plugin but would have
worked with plain Spark. This is behavior is enabled by default but can be disabled with the config
[`spark.cudf.sql.variableFloatAgg.enabled`](additional-functionality/advanced_configs.md#sql.variableFloatAgg.enabled).
This applies to scalar aggregations (`sum`, `avg`, etc.) and to array-level aggregations
(the `aggregate` / `reduce` higher-order function with SUM or PRODUCT) — both delegate to cuDF
parallel reductions and are governed by the same config.

For standard deviation and variance aggregations (`stddev`, `stddev_pop`, `stddev_samp`,
`variance`, `var_pop`, and `var_samp`) on very large finite floating-point values, the exact
mathematical result can exceed the range of a double. In these overflow cases Spark CPU and the cuDF plugin
may report different IEEE floating-point sentinels, such as `NaN` versus
`+Infinity`, because partial aggregate state can be merged in a different order. `-Infinity` is
not an expected outcome for stddev/variance over finite inputs and is not treated as an accepted
overflow sentinel. This is limited to overflow behavior for extreme inputs; ordinary finite
inputs should still match within normal floating-point tolerance.

### `0.0` vs `-0.0`

Floating point allows zero to be encoded as `0.0` and `-0.0`, but the IEEE standard says that they
should be interpreted as the same. Most databases normalize these values to always be `0.0`. Spark
does this in some cases but not all as is documented
[here](https://issues.apache.org/jira/browse/SPARK-32110). The underlying implementation of this
plugin treats them as the same for essentially all processing. This can result in some differences
with Spark for operations, prior to Spark 3.1.0, like sorting, and distinct count.  There are still
differences with [joins, and comparisons](https://github.com/NVIDIA/cudf-spark/issues/294) even
after Spark 3.1.0.

Partition keys for GPU writes distinguish `0.0` from `-0.0`. Iceberg equality-delete keys also
distinguish the two zeros while treating all NaN values as equal. These key-specific semantics do
not change the plugin's behavior for general floating-point comparisons or sorting.

GPU partitioned writes can revisit a signed-zero partition across batches and create an
additional file for that partition. GPU Iceberg appends tolerate these revisits with one
partition writer open at a time, even for inputs rejected by CPU Spark or Iceberg's clustered
writer. Ordered Iceberg merge-on-read UPDATE/MERGE still use clustered data and position-delete
writers: interleaved signed zeros spanning batches can fail with
`Incoming records violate the writer assumption`. The append workaround does not apply to
these operations. Independently, arbitrary group ordering in large Iceberg batches can affect
other partition types; see [#17034](https://github.com/NVIDIA/cudf-spark/issues/17034).

We do not disable operations that produce different results due to `-0.0` in the data because it is
considered to be a rare occurrence.

### `NaN` vs `NaN`

Apache Spark does not have a consistent way to handle `NaN` comparison. Sometimes, all `NaN` are
considered as one unique value while other times they can be treated as different. The outcome of
`NaN` comparison can differ in various operations and also changed between Spark versions.
The cuDF plugin tries to match its output with Apache Spark except for a few operation(s) listed below:
 - `IN` SQL expression: `NaN` can be treated as different values in Spark 3.1.2 and
 prior versions, see [SPARK-36792](https://issues.apache.org/jira/browse/SPARK-36792) for more details.
The cuDF plugin compares `NaN` values as equal for this operation which matches
the behavior of Apache Spark 3.1.3 and later versions.


## Decimal Support

Apache Spark supports decimal values with a precision up to 38. This equates to 128-bits.
When processing the data, in most cases, it is temporarily converted to Java's `BigDecimal` type
which allows for effectively unlimited precision. Overflows will be detected whenever the
`BigDecimal` value is converted back into the Spark decimal type.

The cuDF plugin does not implement a GPU equivalent of `BigDecimal`, but it does implement
computation on 256-bit values to allow the detection of overflows. The points at which overflows
are detected may differ between the CPU and GPU. Spark gives no guarantees that overflows are
detected if an intermediate value could overflow the original decimal type during computation
but the final value does not (e.g.: a sum of values with many large positive values followed by
many large negative values). Spark injects overflow detection at various points during aggregation,
and these points can fluctuate depending on cluster shape and number of shuffle partitions.

## Unicode

Spark delegates Unicode operations to the underlying JVM. Each version of Java complies with a
specific version of the Unicode standard. The SQL plugin does not use the JVM for Unicode support
and is compatible with Unicode version 12.1. Because of this there may be corner cases where Spark
will produce a different result compared to the plugin.

## CSV Reading

Spark allows for stripping leading and trailing white space using various options that are off by
default. For supported `CORRECTED` date formats, whitespace handling follows Spark as described
below. The plugin strips leading and trailing space for other non-string values.

There are also discrepancies/issues with specific types that are detailed below.

### CSV Strings
Writing strings to a CSV file in general for Spark can be problematic unless you can ensure that
your data does not have any line deliminator in it. The GPU accelerated CSV parser handles quoted
line deliminators similar to `multiLine` mode.  But there are still a number of issues surrounding
it and they should be avoided.

Escaped quote characters `'\"'` are not supported well as described by this
[issue](https://github.com/NVIDIA/cudf-spark/issues/129).

The GPU accelerated CSV parser does not replace invalid UTF-8 characters with the Unicode
replacement character �.  Instead it just passes them through as described in this
[issue](https://github.com/NVIDIA/cudf-spark/issues/9560).

### CSV Dates

With `spark.sql.legacy.timeParserPolicy=CORRECTED` (the default since Spark 4.0), CSV dates are
parsed on the GPU with the same results as Spark, in any session time zone, when `dateFormat` is
absent or is one of the following:

- `yyyy-MM-dd`
- `yyyy/MM/dd`
- `yyyy-MM`
- `yyyy/MM`
- `dd/MM/yyyy`
- `yyyy-MM-dd HH:mm:ss`
- `MM-dd`
- `MM/dd`
- `dd-MM`
- `dd/MM`
- `MM/yyyy`
- `MM-yyyy`
- `MM/dd/yyyy`
- `MM-dd-yyyy`
- `MMyyyy`

The scan falls back to the CPU for these dates when:

- `ignoreLeadingWhiteSpace` or `ignoreTrailingWhiteSpace` is `true`. Spark trims only unquoted
  fields, and the GPU parser cannot preserve that distinction.
- On Databricks, the format detected for a date column is not in the list above.

With `EXCEPTION` (the default before Spark 4.0), date parsing supports only the following formats.
`LEGACY` falls back to the CPU.

* `"yyyy-MM-dd"`
* `"yyyy/MM/dd"`
* `"yyyy-MM"`
* `"yyyy/MM"`
* `"MM-yyyy"`
* `"MM/yyyy"`
* `"MM-dd-yyyy"`
* `"MM/dd/yyyy"`
* `"dd-MM-yyyy"`
* `"dd/MM/yyyy"`

### CSV Timestamps
The CSV parser does not support time zones.  It will ignore any trailing time zone information,
despite the format asking for a `XXX` or `[XXX]`. The CSV parser does not support the `TimestampNTZ`
type and will fall back to CPU if `spark.sql.timestampType` is set to `TIMESTAMP_NTZ` or if an 
explicit schema is provided that contains the `TimestampNTZ` type.

The formats supported for timestamps are limited similar to dates.  The first part of the format
must be a supported date format.  The second part must start with a `'T'` to separate the time
portion followed by one of the following formats:

* `HH:mm:ss.SSSXXX`
* `HH:mm:ss[.SSS][XXX]`
* `HH:mm:ss[.SSSXXX]`
* `HH:mm`
* `HH:mm:ss`
* `HH:mm[:ss]`
* `HH:mm:ss.SSS`
* `HH:mm:ss[.SSS]`

The plugin disables GPU timestamp parsing if the configured format is unsupported.

Invalid timestamps in Spark, ones that have the correct format, but the numbers produce invalid
dates or times, can result in an exception by default and how they are parsed can be controlled
through a config. The cuDF plugin does not support any of this and will produce an incorrect
date. Typically, one that overflowed.

### CSV Floating Point

Parsing floating-point values has the same limitations as [casting from string to float](#string-to-float).

Also parsing of some values will not produce bit for bit identical results to what the CPU does.
They are within round-off errors except when they are close enough to overflow to Inf or -Inf which
then results in a number being returned when the CPU would have returned null.

### CSV ANSI day time interval
This type was added in as a part of Spark 3.3.0, and it's not supported on Spark versions before 3.3.0.
Apache Spark can [overflow](https://issues.apache.org/jira/browse/SPARK-38520) when reading ANSI day time interval values.
The cuDF plugin does not overflow and as such is not bug for bug compatible with Spark in this case.

Interval string in csv|Spark reads to|cuDF plugin reads to|Comments|
-----|-------------------------|-----------------|-----------|
interval '106751992' day| INTERVAL '-106751990' DAY | NULL| Spark issue|
interval '2562047789' hour| INTERVAL '-2562047787' HOUR | NULL| Spark issue|

There are two valid textual representations in CSV: the ANSI style and the HIVE style, e.g:

SQL Type|An instance of ANSI style|An instance of HIVE style|
-----|-------------------------------------------|-----------------|
INTERVAL DAY | INTERVAL '100' DAY TO SECOND              | 100|
INTERVAL DAY TO HOUR | INTERVAL '100 10' DAY TO HOUR             | 100 10|
INTERVAL DAY TO MINUTE | INTERVAL '100 10:30' DAY TO MINUTE        | 100 10:30|
INTERVAL DAY TO SECOND | INTERVAL '100 10:30:40.999999' DAY TO SECOND | 100 10:30:40.999999|
INTERVAL HOUR | INTERVAL '10' HOUR                        | 10|
INTERVAL HOUR TO MINUTE | INTERVAL '10:30' HOUR TO MINUTE           | 10:30|
INTERVAL HOUR TO SECOND | INTERVAL '10:30:40.999999' HOUR TO SECOND | 10:30:40.999999|
INTERVAL MINUTE | INTERVAL '30' MINUTE                      | 30|
INTERVAL MINUTE TO SECOND | INTERVAL '30:40.999999' MINUTE TO SECOND  | 30:40.999999|
INTERVAL SECOND | INTERVAL '40.999999' SECOND               | 40.999999|

Currently, the cuDF plugin only supports ANSI style.

## Hive Text File

Hive text files are very similar to CSV, but not exactly the same.

### Hive Text File Floating Point

Parsing floating-point values has the same limitations as [casting from string to float](#string-to-float).

Also parsing of some values will not produce bit for bit identical results to what the CPU does.
They are within round-off errors except when they are close enough to overflow to Inf or -Inf which
then results in a number being returned when the CPU would have returned null.

### Hive Text File Decimal

Hive has some limitations in what decimal values it can parse. The GPU kernels that we use
to parse decimal values do not have the same limitations. This means that there are times
when the CPU version would return a null for an input value, but the GPU version will
return a value. This typically happens for numbers with large negative exponents where
the GPU will return `0` and Hive will return `null`.
See https://github.com/NVIDIA/cudf-spark/issues/7246

## ORC

The ORC format has fairly complete support for both reads and writes. There are only a few known
issues. The reader supports rebasing legacy-calendar ORC timestamps, including Spark 2.4 files,
to Spark's proleptic Gregorian calendar. Rebasing follows the reader JVM's default timezone
after applying the file's writer timezone; `spark.sql.session.timeZone` does not select the
rebase timezone. This also applies to timestamps nested in arrays and structs. Values before
the Common Era and timezones absent from Spark's rebase map use Spark's CPU implementation
within the GPU reader.

This addresses the legacy timestamp case in [#15471](https://github.com/NVIDIA/cudf-spark/issues/15471).
The broader set of historical date/timestamp reading limitations remains tracked in
[#131](https://github.com/NVIDIA/cudf-spark/issues/131). In particular, proleptic Gregorian ORC
timestamps near the October 1582 cutover can still differ from CPU when the writer and reader
use different timezones. A similar issue exists for writing dates as described
[here](https://github.com/NVIDIA/cudf-spark/issues/139). GPU timestamp writes in UTC are supported
from 1590 onward. Timestamps in the last 999 milliseconds before the Unix epoch are read one second
later, matching the Apache ORC format behavior documented in
[NVIDIA/cudf#23391](https://github.com/NVIDIA/cudf/pull/23391). In non-UTC timezones, timestamp
writes fall back to CPU as tracked in
[#15385](https://github.com/NVIDIA/cudf-spark/issues/15385).

ORC writes containing `DATE` columns, including nested `DATE` columns, use the CPU writer by
default. The cuDF ORC writer does not record calendar metadata in the file footer, so readers
can interpret dates before October 15, 1582 incorrectly. Applications that guarantee **every**
written `DATE` value is on or after October 15, 1582 can set
`spark.cudf.sql.format.orc.write.dateType.enabled=true` to allow the GPU writer. The plugin
does not inspect values to enforce this guarantee. Keep the default CPU writer if the data may
include older dates; the opt-in does not add calendar metadata to ORC files. The metadata fix is
tracked in [cuDF #23794](https://github.com/NVIDIA/cudf/issues/23794).

The plugin supports reading `uncompressed`, `snappy`, `zlib` and `zstd` ORC files and writing
 `uncompressed`, `snappy` and `zstd` ORC files.  At this point, the plugin does not have the 
ability to 
fall
 back to the CPU when reading an unsupported compression format, and will error out in that case.

### Push Down Aggregates for ORC

Spark-3.3.0+ pushes down certain aggregations (`MIN`/`MAX`/`COUNT`) into ORC when the user-config
`spark.sql.orc.aggregatePushdown` is set to true.
By enabling this feature, aggregate query performance will improve as it takes advantage of the
statistics information.

**Caution**

Spark ORC reader/writer assumes that all ORC files must have valid column statistics. This assumption
deviates from the [ORC-specification](https://orc.apache.org/specification) which states that statistics
are optional.
When a Spark-3.3.0+ job reads an ORC file with empty file-statistics, it fails while throwing the following
runtime exception:

```bash
org.apache.spark.SparkException: Cannot read columns statistics in file: /PATH_TO_ORC_FILE
E    Caused by: java.util.NoSuchElementException
E        at java.util.LinkedList.removeFirst(LinkedList.java:270)
E        at java.util.LinkedList.remove(LinkedList.java:685)
E        at org.apache.spark.sql.execution.datasources.orc.OrcFooterReader.convertStatistics(OrcFooterReader.java:54)
E        at org.apache.spark.sql.execution.datasources.orc.OrcFooterReader.readStatistics(OrcFooterReader.java:45)
E        at org.apache.spark.sql.execution.datasources.orc.OrcUtils$.createAggInternalRowFromFooter(OrcUtils.scala:428)
```

The Spark community is planning to work on a runtime fallback to read from actual rows when ORC
file-statistics are missing (see [SPARK-34960 discussion](https://issues.apache.org/jira/browse/SPARK-34960)).

*Writing ORC Files*

Timestamp writes use the JVM default timezone, independently of `spark.sql.session.timeZone`,
to match the Apache ORC writer. Named timezones such as `Asia/Shanghai` and `America/New_York`
support GPU writes. Named fixed-offset zones such as `Etc/GMT+5` and `EST` also support GPU
writes when the system timezone database can resolve them. IDs without a resolvable timezone
file, such as `GMT+05:30` and `SystemV/EST5`, fall back to CPU.

There are issues writing ORC files with dates or timestamps that fall within the lost days during
the switch from the Julian to Gregorian calendar, i.e.: between October 3rd, 1582 and October 15th,
1582. Dates or timestamps that fall within the range of lost days will not always be written
properly by the GPU to the ORC file. The values read by the CPU and the GPU may differ with the
CPU often rounding the day up to October 15th, 1582 whereas the GPU does not.

Note that the CPU rounds up dates or timestamps in the lost days range to October 15th, 1582
_before_ writing to the ORC file. If the CPU writes these problematic dates or timestamps to an
ORC file, they will be read properly by both the CPU and the GPU.

*Reading ORC Files*

To take advantage of the aggregate query optimization, where only the ORC metadata is read to
satisfy the query, the ORC read falls back to the CPU as it is a metadata-only query.

## Variant Reads

GPU Variant reads support unshredded physical layouts only, including Variant values
nested in structs, arrays and maps. Raw Parquet scans fall back to CPU when
`spark.sql.variant.allowReadingShredded=true` or Variant extraction is pushed into the
scan. Delta retains its protocol-based checks: shredding or unknown reader features
keep Variant reads on CPU.

Iceberg Variant reads use `spark.sql.variant.allowReadingShredded` as a RAPIDS GPU
eligibility guard. This Spark setting does not restrict Iceberg's CPU reader. When a
shredded Variant column is projected and the setting is `false`, the readers behave
as follows:

| Reader | Result |
| --- | --- |
| Spark Raw Parquet CPU | Fails with `INVALID_VARIANT_FROM_PARQUET.WRONG_NUM_FIELDS`. |
| Iceberg CPU | Reads valid shredded Variant data. |
| RAPIDS Iceberg GPU | Fails during execution with `UnsupportedOperationException`. |

Set `spark.sql.variant.allowReadingShredded=false` for Iceberg v3 only
when the requested Variant columns are stored in unshredded files. The GPU execution
reader validates every projected Variant leaf against the physical-layout predicate
used by the Raw Parquet reader. Exactly two children named `value` and `metadata`,
both `REQUIRED BINARY`, are required. Query planning does not open data files to
check layouts. Execution reuses the already-loaded schema, without additional file
opens, including for nested and imported files resolved by field ID.

If an Iceberg file contains a requested shredded or incompatible Variant layout, the
reader throws `java.lang.UnsupportedOperationException`:

```text
GPU Iceberg reader does not support shredded or incompatible Variant input (column: <column>). Expected exactly two REQUIRED BINARY fields named value and metadata. Set spark.cudf.sql.format.iceberg.read.enabled=false and rerun the query to read Variant with the CPU reader.
```

Spark may wrap this exception in a task/stage failure or `SparkException`. The query
fails without an automatic CPU retry. Rerun with
`spark.sql.variant.allowReadingShredded=true` to keep projected Iceberg Variant scans
on CPU, or set `spark.cudf.sql.format.iceberg.read.enabled=false` to use the CPU
reader for all Iceberg scans. Iceberg's CPU reader can read valid shredded Variant
data with either value of `spark.sql.variant.allowReadingShredded`. Supported
downstream operators may still execute on GPU. Queries that prune all Variant columns
remain eligible for GPU scans even when the files contain shredded Variant data. GPU
Variant writes remain unsupported.

### Variant field extraction

GPU `try_variant_get` supports the registered scalar targets, including decimal targets
with precision up to 38 and nonnegative scale, when incompatible operations and the CPU
expression bridge are enabled. Strict `variant_get` and negative-scale decimal targets
remain on the CPU.

For decimal targets, decimal payloads use Spark's HALF_UP rounding and return SQL null for
final target overflow. Other source representations, including integer, string, boolean, and
floating-point values, are converted by Spark through the CPU bridge.

For timestamp targets, values stored as Variant timestamps stay on the GPU. `parse_json` stores
timestamps as strings; these are converted on the GPU with the plugin's string to timestamp cast in
the session time zone, which matches Spark's `try_variant_get` for the formats Spark reads, with
two exceptions that come from that cast: strings in the earliest second Spark can hold, which
starts at `-290308-12-21T19:59:05Z`
([NVIDIA/cudf-spark-jni#5598](https://github.com/NVIDIA/cudf-spark-jni/issues/5598)), and strings
with a DEL character (0x7F) before the time zone, which Spark returns as null and the GPU reads as
if the DEL were not there. Strings use the bridge when
`spark.rapids.sql.castStringToTimestamp.enabled` is false, or when the GPU cast does not support
the session time zone, such as a fixed offset that is not a whole number of hours (`+05:30`) or a
zone id that Java does not parse (`+8:00`). Booleans, objects, arrays and UUIDs are null, as in
Spark. Values stored as TIMESTAMP_NTZ or DATE, which Spark shifts by the session time zone,
numbers, which Spark reads as seconds, binaries, nanosecond timestamps and TIME values use the
bridge.

SQL-null parents stay on the GPU for every target, and missing paths and encoded Variant
nulls do for every target except decimal. For decimal targets, a missing path or encoded
Variant null uses the bridge, so that malformed object field ids raise Spark's error.
Malformed bytes that extraction reports, rows that Spark's Variant constructor rejects, and
path steps that meet a primitive type ID Spark does not recognize use the bridge so that Spark
raises its error. Any row requiring the bridge sends the entire input batch through CPU
evaluation, even when the surrounding plan contains `GpuVariantGet`. Temporary extraction and
decoding columns are released before CPU conversion.

Native decimal decoding truncates during rescaling, so GPU conversion uses a decimal128
intermediate with precision 38 and scale `min(targetScale + 1, 38)` to preserve rounding.
Values outside that intermediate range fall back even if the final target could hold them;
for example, a decimal value of 5 × 10³⁷ into `decimal(38,0)` needs CPU conversion.
Width-specific decimal payload precision and scale are checked, but these checks do not
validate the entire Variant path. For targets other than decimal, object field ids that are
unsorted or outside the metadata dictionary, which the Variant spec forbids, can return SQL
null where Spark returns a value or raises an error. Malformed or noncanonical object and
metadata encodings may also differ from Spark for any target; incompatible-operation gating
remains in place.

## Parquet

The Parquet format has more configs because there are multiple versions with some compatibility
issues between them. Dates and timestamps are where the known issues exist. For files written
by the CPU on supported Spark versions with both
`spark.sql.parquet.datetimeRebaseModeInWrite` and `spark.sql.parquet.int96RebaseModeInWrite`
set to `CORRECTED`, GPU reads support timestamps before the transition between the Julian
and Gregorian calendars. This does not change LEGACY rebasing or INT96 timestamp-conversion
limitations. When
`spark.sql.legacy.parquet.datetimeRebaseModeInWrite` is set to `LEGACY`, the read may fail for
values occurring before the transition between the Julian and Gregorian calendars, i.e.: date <= 1582-10-04.

When writing `spark.sql.legacy.parquet.datetimeRebaseModeInWrite` is currently ignored as described
[here](https://github.com/NVIDIA/cudf-spark/issues/144).

Starting with Spark 3.5.10, 4.0.5, 4.1.4, and 4.2.1, the CPU vectorized reader rejects malformed
Parquet data pages across `DELTA_BINARY_PACKED`, `RLE`/bit-packed, `DELTA_BYTE_ARRAY`,
`DELTA_LENGTH_BYTE_ARRAY`, and `PLAIN` encodings with `ParquetDecodingException` (Spark 4.0.5+,
4.1.4+, and 4.2.1+ still accept legacy fastparquet extra bit-packed groups within available page
bytes and `RLE` runs exceeding `pageValueCount`). The GPU reader uses libcudf decoders, which
differ on malformed pages as follows:

- `DELTA_BINARY_PACKED` invalid headers, `DELTA_BYTE_ARRAY` invalid prefix lengths or mismatched
  prefix/suffix counts, `DELTA_LENGTH_BYTE_ARRAY` pages with fewer lengths than declared values,
  and `PLAIN` `BINARY` negative or out-of-page lengths are rejected during GPU decoding with a
  `CudfException` instead of `ParquetDecodingException`. With `spark.sql.files.ignoreCorruptFiles=true`,
  the GPU reader skips the corrupt chunk and remaining content in that file (retaining valid files
  in separate partitions or under `PERFILE`, as well as any earlier row-group chunks already
  emitted before the corrupt chunk), whereas the CPU reader may retain rows already decoded from
  earlier valid pages within the same row group. However, when a valid file and a corrupt file
  share a partition under `MULTITHREADED` or `COALESCING` with combine mode enabled, combine mode
  can merge both files into a single buffer and drop the valid file's rows as well
  ([#17620](https://github.com/NVIDIA/cudf-spark/issues/17620)).
- `RLE` / bit-packed pages: fastparquet releases before 2026.9.0 can write a bit-packed run that
  declares more groups than are needed to encode a nullable page when the value count is a multiple
  of eight (fastparquet writes NaN as null by default). Spark 4.0.5+, 4.1.4+, and 4.2.1+ still
  accept these legacy fastparquet extra groups within available page bytes and `RLE` runs exceeding
  `pageValueCount`, while rejecting overflowing or out-of-bytes bit-packed group counts and
  truncated varints (`SPARK-59832`); Spark 3.5.10 rejects legacy fastparquet files too, whereas the
  non-vectorized reader accepts them. The GPU reader currently accepts overflowing/out-of-bytes
  bit-packed group counts and oversized `RLE` runs as well (returning rows under both
  `ignoreCorruptFiles=false` and `true`). In addition, a truncated `RLE` varint header can hang GPU
  decoding ([#17613](https://github.com/NVIDIA/cudf-spark/issues/17613)).
- `DELTA_LENGTH_BYTE_ARRAY` negative or oversized value lengths are not rejected during GPU
  decoding: oversized lengths silently return rows, while negative lengths can fail downstream in
  `ColumnarToRow` with `NegativeArraySizeException` (bypassing `ignoreCorruptFiles=true`) or return
  corrupted bytes when filtered out before `ColumnarToRow`
  ([#17615](https://github.com/NVIDIA/cudf-spark/issues/17615)).
- Truncated `PLAIN` fixed-width pages (fewer bytes than declared values or skip distance) silently
  return rows on the GPU ([#17614](https://github.com/NVIDIA/cudf-spark/issues/17614)).

Set [`spark.cudf.sql.format.parquet.read.enabled`](additional-functionality/advanced_configs.md#sql.format.parquet.read.enabled)
to `false` to preserve Spark's CPU behavior for affected files.

The plugin supports reading and writing `uncompressed`, `snappy`, `gzip` and `zstd` Parquet files.
At this point, the plugin cannot fall back to the CPU when reading an unsupported compression
format, and will error out in that case.

### Troubleshooting compression on writes

If a Parquet write fails in nvCOMP, rerun the same job with the same codec and ask
libcudf to compress on the CPU. For a gzip write, add the following options to
`spark-submit` before the application resource.

```shell
--conf spark.executorEnv.LIBCUDF_HOST_COMPRESSION=ON \
--conf spark.executorEnv.LIBCUDF_NUM_HOST_WORKERS=4
```

When both implementations are available, `ON` selects host compression and
`OFF` (the default) selects device compression. A codec with only one implementation
still uses that implementation. The setting also applies to supported ORC writes.
It does not change the file codec, move the entire writer to the CPU or affect reads.

The worker count is optional. It sets the size of shared libcudf host worker pools
in each executor process, so it can affect other operations too. Choose a value
that fits the executor's CPU allocation. Remove the options and start new executors
to restore the defaults.

## Delta Lake Parquet format version

OSS Delta Lake 4.3 lets a table choose the Parquet data page version of the files Delta writes
through the `delta.parquet.format.version` table property, or the `parquet.writer.version`
Spark configuration when the property is unset. The plugin's GPU Parquet writer only writes
`DataPageV1` pages: libcudf can write version 2 page headers, but the cuDF Java API does not
expose that option yet. A write whose requested version resolves to `1.0.0`, or that does not
request one, stays on the GPU. A write that resolves to a newer version, which would produce
`DataPageV2` pages, falls back to the CPU for append, overwrite, CTAS, RTAS, UPDATE, DELETE,
MERGE, OPTIMIZE, REORG, `replaceWhere` and dynamic partition overwrite. Delta 4.3
knows the versions `1.0.0` and `2.12.0` and picks the highest known one that is at or below the
requested value, so `2.0.0` through `2.11.x` resolve to `1.0.0` and stay on the GPU. An
invalid value falls back so that the CPU raises Delta's own error. A table can hold files of both
page versions, and the GPU reads both.

## Delta Lake selective replacement

Delta Lake 4.3 `replaceOn` and `replaceUsing` writes support GPU acceleration,
including targets with persistent deletion vectors. See
[Delta Lake selective replacement](additional-functionality/delta-lake-selective-replacement.md)
for supported versions, configuration, examples, and limitations.

## Delta Lake low shuffle merge on Databricks Runtime 17.3

Low shuffle merge is disabled by default because Delta Lake 2.4 does not support it
with change data feed enabled. To enable it on Databricks Runtime 17.3, set
`spark.cudf.sql.delta.lowShuffleMerge.enabled=true`. The Parquet reader can use `PERFILE`
or `MULTITHREADED`. With `COALESCING` or `AUTO`, touched-file discovery uses the
multithreaded reader to preserve file-relative row indices. OSS Delta Lake 2.4 still
requires `PERFILE`.

Low shuffle merge also requires both
`spark.cudf.sql.delta.deletionVectors.predicatePushdown.enabled=true` and
`spark.databricks.delta.deletionVectors.useMetadataRowIndex=true`. If either is `false`,
MERGE falls back to classic GPU merge. In particular, remove the `useMetadataRowIndex=false`
setting recommended for older runtimes when enabling low shuffle merge on Databricks Runtime 17.3.

Tables with columns whose logical or physical name matches a deletion-vector skip-row marker
use classic GPU merge to avoid corrupting those values during discovery and temporary-DV rewrites; see
[the native reader column-collision issue](https://github.com/NVIDIA/cudf-spark/issues/16381).

On Databricks Runtime 17.3, tables with existing deletion vectors fall back to classic
GPU merge before low shuffle merge builds temporary deletion vectors. MERGE operations
that write persistent deletion vectors also use classic merge, on the GPU when it can
write them and on the CPU otherwise (see
[Delta Lake GPU support on Databricks](download.md#delta-lake-gpu-support-on-databricks)).
A MERGE writes them when the table has deletion vectors enabled and
`spark.databricks.delta.merge.deletionVectors.persistent` is `true`, which is the Delta
Lake default. On tables with deletion vectors enabled, low shuffle merge therefore runs
only when that setting is `false`. Classic GPU merge leaves unmodified rows in place and
marks the replaced rows with deletion vectors, while low shuffle merge rewrites every
touched file.

Tables with row tracking enabled fall back to classic GPU merge, even when
[`spark.cudf.sql.delta.lowShuffleMerge.enabled`](additional-functionality/advanced_configs.md#sql.delta.lowShuffleMerge.enabled)
is `true`. Databricks Runtime 17.3 exposes nullable row-tracking metadata fields that
the GPU scans required by low shuffle merge cannot currently replace. The classic
merge path preserves row IDs and row commit versions; enabling low shuffle merge
does not provide the low-shuffle optimization for these tables.

The row-tracking regression currently verifies this fallback, not native low-shuffle
row-tracking execution. Supporting that execution path and adding a regression that
forbids fallback remain follow-up work under [#11079](https://github.com/NVIDIA/cudf-spark/issues/11079).

## JSON

JSON, despite being a standard format, has some ambiguity in it. Spark also offers the ability to allow 
some invalid JSON to be parsed. We have tried to provide JSON parsing that is compatible with 
what Apache Spark does support. Note that Spark itself has changed through different releases, and we will
try to call out which releases we offer different results for. JSON parsing is enabled by default
except for date and timestamp types where we still have work to complete. If you wish to disable
JSON Scan you can set `spark.cudf.sql.format.json.enabled` or
`spark.cudf.sql.format.json.read.enabled` to false. To disable `from_json` you can set 
`spark.cudf.sql.expression.JsonToStructs` to false.

### Limits

In versions of Spark before 3.5.0 there is no maximum to how deeply nested JSON can be. After 
3.5.0 this was updated to be 1,000 by default. The current GPU implementation of JSON Scan and 
`from_json` limits this to 254 no matter what version of Spark is used. If the nesting level is
over this the JSON is considered invalid and all values will be returned as nulls.
`get_json_object` and `json_tuple` have a maximum nesting depth of 64. An exception is thrown if
the nesting depth goes over the maximum.

Spark 3.5.0 and above have limits on maximum string length (20,000,000) and maximum number length
(1,000, tunable through the `maxNumLen` option where supported). We do not enforce the string
length limit on the GPU. The `from_json` map schemas (`MAP<STRING,STRING>` and
`MAP<STRING,ARRAY<STRING>>`) enforce only the fixed default cap of 1,000 digits (excluding signs,
`.`, `e`/`E`, and leading zeros; including exponent digits) for integer and floating-point tokens
alike: a number past it makes the record a bad record, so the whole row is returned as null, the
same as Spark 3.5.0+ with the default `maxNumLen`. On Spark versions prior to 3.5.0, CPU has no
number-length cap, so the GPU `from_json` map path still enforces this 1,000-digit cap
unconditionally and rejects >1,000-digit numbers that CPU accepts. On Spark 3.5.0+, an explicit
`maxNumLen` other than the default runs the `from_json` map path on the CPU because the GPU has no
matching option (the option key is matched case-insensitively, as Spark does). JSON Scan and the
`from_json` struct path do not enforce a number-length cap, so a value the CPU rejects there can be
read on the GPU.

We, like Spark, cannot support an JSON string that is larger than 2 GiB is size.

### JSON Validation

Spark supports the option `allowNonNumericNumbers`. Versions of Spark prior to 3.3.0 where inconsistent between
quoted and non-quoted values ([SPARK-38060](https://issues.apache.org/jira/browse/SPARK-38060)). The
GPU implementation is consistent with 3.3.0 and above.

### JSON Floating Point Types

Parsing floating-point values has the same limitations as [casting from string to float](#string-to-float).

### JSON Integral Types

Versions of Spark prior to 3.3.0 would parse quoted integer values, like "1". But 3.3.0 and above consider
these to be invalid and will return `null` when parsed as an Integral types. The GPU implementation
follows 3.3.0 and above.

### JSON Decimal Types

Spark supports parsing decimal types either formatted as floating point number or integral numbers, even if it is
in a quoted string. If it is in a quoted string the local of the JVM is used to determine the number format.
If the local is not for the `US`, which is the default we will fall back to the CPU because we do not currently
parse those numbers correctly. The `US` format removes all commas ',' from the quoted string.
As a part of this, though, non-arabic numbers are also supported. We do not support parsing these numbers
see [issue 10532](https://github.com/NVIDIA/cudf-spark/issues/10532).

### JSON Date/Timestamp Types 

Dates and timestamps are not supported by default in JSON parser, since the GPU implementation is not 100%
compatible with Apache Spark.
If needed, they can be turned on through the config `spark.cudf.sql.json.read.datetime.enabled`.
This config works for both JSON scan and `from_json`. Once enabled, the JSON parser still does
not support the `TimestampNTZ` type and will fall back to CPU if `spark.sql.timestampType` is set
to `TIMESTAMP_NTZ` or if an explicit schema is provided that contains the `TimestampNTZ` type.

There is currently no support for reading numeric values as timestamps and null values are returned instead
([#4940](https://github.com/NVIDIA/cudf-spark/issues/4940)). A workaround would be to read as longs and then cast to timestamp.

### JSON Arrays and Structs with Overflowing Numbers

Spark is inconsistent between versions in how it handles numbers that overflow that are nested in either an array
or a non-top-level struct. In some versions only the value that overflowed is marked as null. In other versions the
wrapping array or struct is marked as null. We currently only mark the individual value as null. This matches 
versions 3.4.2 and above of Spark for structs. Arrays on most versions of spark invalidate the entire array if there
is a single value that overflows within it.

### Duplicate Struct Names

The JSON specification technically allows for duplicate keys in a struct, but does not explain what to 
do with them. In the case of Spark it is inconsistent between operators which value wins. `get_json_object`
depends on the query being performed. We do not always match what Spark does. We do match it in many cases,
but we consider this enough of a corner case that we have not tried to make it work in all cases.

We also do not support schemas where there are duplicate column names. We just fall back to the CPU for those cases.

### JSON Normalization (String Types)

In versions of Spark prior to 4.0.0 input JSON Strings were parsed to JSON tokens and then converted back to
strings. This effectively normalizes the output string. So things like single quotes are transformed into double
quotes, floating point numbers are parsed and converted back to strings possibly changing the format, and
escaped characters are converted back to their simplest form. We try to support this on the GPU as well. Single quotes
will be converted to double quotes. Only `get_json_object`, `json_tuple`, and the `from_json` map
path (`MAP<STRING,STRING>` and `MAP<STRING,ARRAY<STRING>>` schemas; see the `from_json` Function
section below) attempt to normalize floating-point numbers. The `from_json` map path also
normalizes escape characters for map keys, leaf string values/elements, and nested object/array
strings; the `from_json` struct path and general JSON Scan still do not normalize escape
characters.

### `from_json` Function

`JsonToStructs` or `from_json` is based on the same code as reading a JSON lines file.  There are
a few differences with it.

The main difference is that `from_json` supports parsing Maps and Arrays directly from a JSON column, whereas
JSON Scan only supports parsing top level structs. The GPU implementation of `from_json` has support for parsing
a `MAP<STRING,STRING>` or `MAP<STRING,ARRAY<STRING>>` as a top level schema, but does not currently support
arrays at the top level.

For map schemas, keys, values, and array elements (`MAP<STRING,ARRAY<STRING>>`) are normalized to
match Spark's Jackson rendering rather than returned as raw JSON text: strings and keys are
de-quoted and JSON-unescaped, JSON objects and nested arrays are re-serialized compactly (with
inner keys/strings re-escaped and inner numbers re-rendered), numbers are re-rendered canonically
(`007` -> `7` with `allowNumericLeadingZeros`, `1.00000` -> `1.0`, `1e2` -> `100.0`), and
non-numeric numbers are quoted (`NaN` -> `"NaN"`, `Infinity` -> `"Infinity"` with
`allowNonNumericNumbers`).

Three caveats are known:

- **Invalid UTF-8**: Spark decodes input through an `InputStreamReader`, replacing invalid byte
  sequences with `U+FFFD`, while the GPU copies raw bytes through unchanged.
- **Floating-point formatting**: parsing is correctly rounded (matching Java `Double.parseDouble`),
  but formatting can still differ slightly from Spark's JVM `Double.toString` on two edge classes:
  plain short decimals (up to 15 significant digits and decimal scale in `[-22, 22]`) use the GPU's
  Ryu-based shortest-representation formatter (`ftos_converter`) rather than legacy JDK
  `FloatingDecimal.dtoa`, and values outside that range match OpenJDK 11 legacy
  `FloatingDecimal.dtoa` (JDK 8/11/17) rather than JDK 19+'s Schubfach algorithm on the few
  boundary bit patterns where those JDKs differ.
- **`maxNumLen`**: on Spark 3.5.0+, an explicit `maxNumLen` option other than the Spark default
  (`1000`) runs the map path on the CPU (see the Limits section above).

A map value that is the JSON `null` literal keeps its pair and yields a SQL NULL value (for
`MAP<STRING,ARRAY<STRING>>`, a null inner list). For `MAP<STRING,ARRAY<STRING>>`, a map value that
is neither a JSON array nor the JSON `null` literal (i.e., a scalar or object) makes the entire row
null, matching Spark's PERMISSIVE bad-record handling. A number past the 1,000-digit cap makes the
row null the same way, whether it is a value, an array element, or buried inside a nested value
(see the Limits section above). Duplicate keys are kept in document order on every supported Spark
version: `JacksonParser.convertMap` builds `ArrayBasedMapData` directly, so
`spark.sql.mapKeyDedupPolicy` never applies to `from_json`.

### `to_json` Function

Known issues are:

- There can be rounding differences when formatting floating-point numbers as strings. For example, Spark may
  produce `-4.1243574E26` but the GPU may produce `-4.124357351E26`.
- Not all JSON options are respected

### `get_json_object` Function

Known issue:
- [Floating-point number normalization error](https://github.com/NVIDIA/cudf-spark-jni/issues/1922). `get_json_object` floating-point number normalization on the GPU could sometimes return incorrect results if the string contains high-precision values, see the String to Float and Float to String section for more details.

## Avro

The Avro format read is a very experimental feature which is expected to have some issues, so we disable
it by default. If you would like to test it, you need to enable `spark.cudf.sql.format.avro.enabled` and
`spark.cudf.sql.format.avro.read.enabled`.

Currently, the GPU accelerated Avro reader doesn't support reading the Avro version 1.2 files.

### Supported types

The boolean, byte, short, int, long, float, double, string are supported in current version.

## Regular Expressions

The following Apache Spark regular expression functions and expressions are supported on the GPU:

- `RLIKE`
- `regexp`
- `regexp_extract`
- `regexp_extract_all`
- `regexp_like`
- `regexp_replace`
- `string_split`
- `str_to_map`

Regular expression evaluation on the GPU is enabled by default when the UTF-8 character set is used
by the current locale. Execution will fall back to the CPU for regular expressions that are not yet
supported on the GPU, and in environments where the locale does not use UTF-8. However, there are
some edge cases that will still execute on the GPU and produce different results to the CPU. To
disable regular expressions on the GPU, set `spark.cudf.sql.regexp.enabled=false`.

These are the known edge cases where running on the GPU will produce different results to the CPU:

- Regular expressions that contain an end of line anchor '$' or end of string anchor '\Z' immediately
 next to a newline or a repetition that produces zero or more results
 ([#5610](https://github.com/NVIDIA/cudf-spark/pull/5610))`
- Word and non-word boundaries, `\b` and `\B`

The following regular expression patterns are not yet supported on the GPU and will fall back to the CPU.

- Line anchors `^` and `$` are not supported in some contexts, such as when combined with a choice (`^|a` or `$|a`).
- String anchor `\Z` is not supported by `regexp_replace`, and in some rare contexts.
- String anchor `\z` is not supported.
- Patterns containing an end-of-line or string anchor immediately next to a newline or repetition that produces zero
  or more results
- Patterns containing end-of-line anchors like `$` or `\Z` immediately followed by 
  escape sequences (e.g., `\w`, `\b`) are not supported.
- Line anchor `$` and string anchors `\Z` are not supported in patterns containing `\W` or `\D`
- Line and string anchors are not supported by `string_split` and `str_to_map`
- Lazy quantifiers within a choice block such as `(2|\u2029??)+` 
- Possessive quantifiers, such as `a*+`
- Repetition counts greater than 999, such as `a{1000}`
- Character classes that use union, intersection, or subtraction semantics, such as `[a-d[m-p]]`, `[a-z&&[def]]`,
  or `[a-z&&[^bc]]`
- Lookahead/lookbehind groups: `(?=a)`, `(?!a)`, `(?<=a)`, `(?<!a)`
- Independent groups: `(?>a)`
- Named capture groups: `(?<n>a)`
- Empty groups: `()`
- Inline flags other than case-insensitive matching, such as `(?m)`, `(?s)`, or `(?x)`
- Case-insensitive matching (`(?i)`) that applies to a letter-valued escape, such as `(?i)\x61`
- Case-insensitive matching of `\p{Lower}` and `\p{Upper}` (and their `\P` counterparts) on Spark versions
  below 4.0, to preserve pre-[JDK-8214245](https://bugs.openjdk.org/browse/JDK-8214245) behavior
- Empty pattern: `""`

Work is ongoing to increase the range of regular expressions that can run on the GPU.

## URL Parsing

`parse_url` QUERY with a column key could produce different results on CPU and GPU. In Spark, the `key` in `parse_url` could act like a regex, but GPU will match the key exactly. If key is literal, GPU will check if key contains regex special characters and fallback to CPU if it does, but if key is column, it will not be able to fallback. For example, `parse_url("http://foo/bar?abc=BAD&a.c=GOOD", QUERY, "a.c")` will return "BAD" on CPU, but "GOOD" on GPU. See the Spark issue: https://issues.apache.org/jira/browse/SPARK-44500

## Timestamps

Spark stores timestamps internally relative to the JVM time zone.  Converting an arbitrary timestamp
between time zones is not currently supported on the GPU. Therefore operations involving timestamps
will only be GPU-accelerated if the time zone used by the JVM is UTC.

## Windowing

### Window Functions

With ANSI mode enabled, `SUM` of `BIGINT` values currently falls back to CPU for `ROWS` frames
with finite lower and upper bounds that can contain more than one row. Spark checks
each addition in frame order, so an intermediate `BIGINT` overflow must raise an error
even if later values bring the final sum back into range. Single-row frames and
non-ANSI sums remain eligible for GPU execution. Other non-running frames that stay on GPU
(such as half-unbounded `ROWS` with positive upper or finite lower bounds, full-unbounded
frames, and bounded `RANGE` frames) do not yet preserve this intermediate overflow check
(tracked in cudf-spark issue #17072).
This fallback also applies when an optimizer projects small Decimal values into `BIGINT`
attributes before a bounded `ROWS` window, while an inline `SUM(UnscaledValue(...))` for
Decimal precision at most 8 remains GPU eligible.

Because of ordering differences between the CPU and the GPU window functions especially row based
window functions like `row_number`, `lead`, and `lag` can produce different results if the ordering
includes both `-0.0` and `0.0`, or if the ordering is ambiguous. Spark can produce different results
from one run to another if the ordering is ambiguous on a window function too.

### Range Window

When the order-by column of a range based window is numeric type like `byte/short/int/long` and
the range boundary calculated for a value has overflow, CPU and GPU will get different results.

For example, consider the following dataset:

``` console
+------+---------+
| id   | dollars |
+------+---------+
|    1 |    NULL |
|    1 |      13 |
|    1 |      14 |
|    1 |      15 |
|    1 |      15 |
|    1 |      17 |
|    1 |      18 |
|    1 |      52 |
|    1 |      53 |
|    1 |      61 |
|    1 |      65 |
|    1 |      72 |
|    1 |      73 |
|    1 |      75 |
|    1 |      78 |
|    1 |      84 |
|    1 |      85 |
|    1 |      86 |
|    1 |      92 |
|    1 |      98 |
+------+---------+
```

After executing the SQL statement:

``` sql
SELECT
 COUNT(dollars) over
    (PARTITION BY id
    ORDER BY CAST (dollars AS Byte) ASC
    RANGE BETWEEN 127 PRECEDING AND 127 FOLLOWING)
FROM table
```

The results will differ between the CPU and GPU due to overflow handling.

``` console
CPU: WrappedArray([0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0])
GPU: WrappedArray([0], [19], [19], [19], [19], [19], [19], [19], [19], [19], [19], [19], [19], [19], [19], [19], [19], [19], [19], [19])
```

To enable byte-range windowing on the GPU, set
[`spark.cudf.sql.window.range.byte.enabled`](additional-functionality/advanced_configs.md#sql.window.range.byte.enabled) to true.

We also provide configurations for other integral range types:

- [`spark.cudf.sql.window.range.short.enabled`](additional-functionality/advanced_configs.md#sql.window.range.short.enabled)
- [`spark.cudf.sql.window.range.int.enabled`](additional-functionality/advanced_configs.md#sql.window.range.int.enabled)
- [`spark.cudf.sql.window.range.long.enabled`](additional-functionality/advanced_configs.md#sql.window.range.long.enabled)

The reason why we default the configurations to false for byte/short and to true for int/long is that
we think the most real-world queries are based on int or long.

## Parsing strings as dates or timestamps

When converting strings to dates or timestamps using functions like `to_date` and `unix_timestamp`,
the specified format string will fall into one of three categories:

- Supported on GPU and 100% compatible with Spark
- Supported on GPU but may produce different results to Spark
- Unsupported on GPU

The formats which are supported on GPU vary depending on the setting for `timeParserPolicy`.

### CORRECTED and EXCEPTION timeParserPolicy

With timeParserPolicy set to `CORRECTED` or `EXCEPTION` (the default), the following formats are supported
on the GPU without requiring any additional settings.

- `yyyy-MM-dd`
- `yyyy/MM/dd`
- `yyyy-MM`
- `yyyy/MM`
- `dd/MM/yyyy`
- `yyyy-MM-dd HH:mm:ss`
- `MM-dd`
- `MM/dd`
- `dd-MM`
- `dd/MM`
- `MM/yyyy`
- `MM-yyyy`
- `MM/dd/yyyy`
- `MM-dd-yyyy`
- `MMyyyy`

With `CORRECTED`, timestamp parsing also supports the hourless AM/PM formats `a`
and `mm:ss a`. The `a` format parses AM as midnight and PM as noon. The
`mm:ss a` format preserves the parsed minute and second while applying the same
missing-hour default. Under `LEGACY` and `EXCEPTION`, both formats fall back to
CPU even when incompatible date formats are enabled.

`CORRECTED` timestamp parsing also supports `yyyy-MM-dd` followed by a space or the
quoted literal `'T'`, then `HH:mm:ss`, optionally followed by `.SSS` and an offset
pattern `X`, `XX`, or `XXX`. For example, `yyyy-MM-dd HH:mm:ss.SSS` and
`yyyy-MM-dd'T'HH:mm:ss.SSSXXX` run on the GPU without enabling incompatible formats.
`SSS` accepts one to three fractional digits. `X` accepts `+08` or `+0830`, `XX`
requires `+0830`, and `XXX` requires `+08:30`; all three also accept `Z` for UTC.
`T` and `Z` are case-insensitive when parsing. On JDK 8, `XX` and `XXX` also accept
optional offset seconds and an empty fractional part before an offset, matching Spark
on that JDK.
An explicit offset takes precedence over the session timezone. These additional
parsing formats fall back to CPU under `LEGACY` and `EXCEPTION`, including when
incompatible formats are enabled.

Under `CORRECTED` and `EXCEPTION`, `date_format` and `from_unixtime` also support
`a`, `mm:ss a`, `yyyy-MM-dd HH:mm:ss.SSS`, `yyyy-MM-dd'T'HH:mm:ss`, and
`yyyy-MM-dd'T'HH:mm:ss.SSS` without enabling incompatible formats. Formatting with
`X`, `XX`, or `XXX` still falls back to CPU.

Valid Spark date/time formats that do not appear in the list above may also be supported but have not been
extensively tested and may produce different results compared to the CPU. Known issues include:

- Valid dates and timestamps followed by trailing characters (including whitespace) may be parsed to non-null
  values on GPU where Spark would treat the data as invalid and return null
- Twelve-hour formats using `hh` support valid hour values from `01` through `12`, with
  `12 AM` representing midnight and `12 PM` representing noon. Invalid values such as `00`
  and `13` may be parsed to non-null values on GPU where Spark returns null.
- When a twelve-hour format requires `a`, missing or unrecognized AM/PM text may be accepted
  on GPU where Spark returns null. Other invalid date or time fields in the same input, such
  as February 30, minute 60, or second 60, may also be normalized instead of returning null.

To attempt to use other formats on the GPU, set
[`spark.cudf.sql.incompatibleDateFormats.enabled`](additional-functionality/advanced_configs.md#sql.incompatibleDateFormats.enabled)
to `true`.

Except for the additional `CORRECTED` timestamp patterns above, formats containing any
of the following characters are unsupported and will fall back to CPU:

```
'k', 'K','z', 'V', 'c', 'F', 'W', 'Q', 'q', 'G', 'A', 'n', 'N',
'O', 'X', 'p', '\'', '[', ']', '#', '{', '}', 'Z', 'w', 'e', 'E', 'x', 'Z', 'Y'
```

Formats that contain any of the following words are unsupported and will fall back to CPU:

```
"u", "uu", "uuu", "uuuu", "uuuuu", "uuuuuu", "uuuuuuu", "uuuuuuuu", "uuuuuuuuu", "uuuuuuuuuu",
"y", "yy", yyy", "yyyyy", "yyyyyy", "yyyyyyy", "yyyyyyyy", "yyyyyyyyy", "yyyyyyyyyy",
"D", "DD", "DDD", "s", "m", "H", "h", "M", "MMM", "MMMM", "MMMMM", "L", "LLL", "LLLL", "LLLLL",
"d", "S", "SS", "SSSS", "SSSSS", "SSSSSSSSS", "SSSSSSS", "SSSSSSSS"
```

### LEGACY timeParserPolicy

With timeParserPolicy set to `LEGACY` and
[`spark.cudf.sql.incompatibleDateFormats.enabled`](additional-functionality/advanced_configs.md#sql.incompatibleDateFormats.enabled)
set to `true`, and `spark.sql.ansi.enabled` set to `false`, the following formats are supported but not
guaranteed to produce the same results as the CPU:

- `dd-MM-yyyy`
- `dd/MM/yyyy`
- `yyyy/MM/dd`
- `yyyy-MM-dd`
- `yyyy-mm-dd`
- `yyyyMMdd`
- `yyyymmdd`
- `yyyy/MM/dd HH:mm:ss`
- `yyyy-MM-dd HH:mm:ss`
- `yyyyMMdd HH:mm:ss`

LEGACY timeParserPolicy support has the following limitations when running on the GPU:

- Only 4 digit years are supported
- The proleptic Gregorian calendar is used instead of the hybrid Julian+Gregorian calendar
  that Spark uses in legacy mode
- When format is/contains `yyyyMMdd` or `yyyymmdd`, GPU only supports 8 digit strings for these formats.
  Spark supports like 7 digit `2024101` string while GPU does not support. Only tested `UTC` and
  `Asia/Shanghai` timezones.
- When format is `yyyy-mm-dd`, only supports 2 digit `mm` and 2 digit `dd`. Only tested `UTC` and
  `Asia/Shanghai` timezones.

## Formatting dates and timestamps as strings

When formatting dates and timestamps as strings using functions such as `from_unixtime`, only a
subset of valid format strings are supported on the GPU.

With timeParserPolicy set to `LEGACY`, `date_format` and `from_unixtime` additionally support
`yyyy-MM-dd HH:mm:ss.SSS` when
[`spark.cudf.sql.incompatibleDateFormats.enabled`](additional-functionality/advanced_configs.md#sql.incompatibleDateFormats.enabled)
is set to `true`. Parsing strings with this format remains unsupported in `LEGACY` mode.

Formats that contain any of the following characters are unsupported and will fall back to CPU:

```
'k', 'K','z', 'V', 'c', 'F', 'W', 'Q', 'q', 'G', 'A', 'n', 'N',
'O', 'X', 'p', '\'', '[', ']', '#', '{', '}', 'Z', 'w', 'e', 'E', 'x', 'Z', 'Y'
```

Formats that contain any of the following words are unsupported and will fall back to CPU:

```
"u", "uu", "uuu", "uuuu", "uuuuu", "uuuuuu", "uuuuuuu", "uuuuuuuu", "uuuuuuuuu", "uuuuuuuuuu",
"y", yyy", "yyyyy", "yyyyyy", "yyyyyyy", "yyyyyyyy", "yyyyyyyyy", "yyyyyyyyyy",
"D", "DD", "DDD", "s", "m", "H", "h", "M", "MMM", "MMMM", "MMMMM", "L", "LLL", "LLLL", "LLLLL",
"d", "S", "SS", "SSSS", "SSSSS", "SSSSSSSSS", "SSSSSSS", "SSSSSSSS"
```

Note that this list differs very slightly from the list given in the previous section for parsing
strings to dates because the two-digit year format `"yy"` is supported when formatting dates as
strings but not when parsing strings to dates.

## Casting between types

In general, performing `cast` and `ansi_cast` operations on the GPU is compatible with the same
operations on the CPU. However, there are some exceptions. For this reason, certain casts are
disabled on the GPU by default and require configuration options to be specified to enable them.

### Float to Decimal

The GPU will use a different strategy from Java's BigDecimal to handle/store decimal values, which
leads to restrictions:
* Float values cannot be larger than `1e18` or smaller than `-1e18` after conversion.
* The results produced by GPU slightly differ from the default results of Spark.

This configuration is enabled by default. To disable this operation on the GPU set
[`spark.cudf.sql.castFloatToDecimal.enabled`](additional-functionality/advanced_configs.md#sql.castFloatToDecimal.enabled) to `false`

### Float to Integral Types

With both `cast` and `ansi_cast`, Spark uses the expression `Math.floor(x) <= MAX && Math.ceil(x) >=
MIN` to determine whether a floating-point value can be converted to an integral type. Prior to
Spark 3.1.0 the MIN and MAX values were floating-point values such as `Int.MaxValue.toFloat` but
starting with 3.1.0 these are now integral types such as `Int.MaxValue` so this has slightly
affected the valid range of values and now differs slightly from the behavior on GPU in some cases.

This configuration is enabled by default. To disable this operation on the GPU set
[`spark.cudf.sql.castFloatToIntegralTypes.enabled`](additional-functionality/advanced_configs.md#sql.castFloatToIntegralTypes.enabled)
to `false`.

### Float to String

The cuDF plugin uses a method based on [ryu](https://github.com/ulfjack/ryu) when converting floating point data type to string. As a result the computed string can differ from the output of Spark in some cases: sometimes the output is shorter (which is arguably more accurate) and sometimes the output may differ in the precise digits output.

This configuration is enabled by default. To disable this operation on the GPU set
[`spark.cudf.sql.castFloatToString.enabled`](additional-functionality/advanced_configs.md#sql.castFloatToString.enabled) to `false`.

The `format_number` function also uses [ryu](https://github.com/ulfjack/ryu) as the solution when formatting floating-point data types to 
strings, so results may differ from Spark in the same way. To disable this on the GPU, set 
[`spark.cudf.sql.formatNumberFloat.enabled`](additional-functionality/advanced_configs.md#sql.formatNumberFloat.enabled) to `false`.

### String to Float

Casting from string to double on the GPU returns incorrect results when the string represents any 
number in the following ranges. In both cases the GPU returns `Double.MaxValue`. The default behavior 
in Apache Spark is to return `+Infinity` and `-Infinity`, respectively.

- `1.7976931348623158E308 <= x < 1.7976931348623159E308`
- `-1.7976931348623159E308 < x <= -1.7976931348623158E308`

Casting from string to double on the GPU could also sometimes return incorrect results if the string 
contains high precision values. Apache Spark rounds the values to the nearest double, while the GPU 
truncates the values directly.

Also, the GPU does not support casting from strings containing hex values to floating-point types.

This configuration is enabled by default. To disable this operation on the GPU set
[`spark.cudf.sql.castStringToFloat.enabled`](additional-functionality/advanced_configs.md#sql.castStringToFloat.enabled) to `false`.

### Hexadecimal to Binary

The GPU supports `unhex` for string input. It returns binary data, treats an odd number of hex
digits as if a leading zero were present, and returns null for invalid input. The permissive
hexadecimal form of `to_binary` in Spark 3.3 is also supported. Error-raising hexadecimal
`to_binary` in Spark 3.4 and later falls back to the CPU.
`try_to_binary(..., 'hex')` also falls back to the CPU on Spark 3.4 and later.

Spark 3.3.0 and 3.3.1 decode an odd number of hex digits incorrectly on the CPU
([SPARK-40924](https://issues.apache.org/jira/browse/SPARK-40924)). This also affects Databricks
Runtime 17.3. For example, `unhex('ABC')` returns `0xBC00` instead of
`0x0ABC`. The GPU returns the corrected result for every Spark version, so results for
odd-length input differ from the CPU on those runtimes.

### String to Date

The following formats/patterns are supported on the GPU. Timezone of UTC is assumed.

| Format or Pattern     | Supported on GPU? |
| --------------------- | ----------------- |
| `"yyyy"`              | Yes               |
| `"yyyy-[M]M"`         | Yes               |
| `"yyyy-[M]M "`        | Yes               |
| `"yyyy-[M]M-[d]d"`    | Yes               |
| `"yyyy-[M]M-[d]d "`   | Yes               |
| `"yyyy-[M]M-[d]d *"`  | Yes               |
| `"yyyy-[M]M-[d]d T*"` | Yes               |
| `"epoch"`             | Yes               |
| `"now"`               | Yes               |
| `"today"`             | Yes               |
| `"tomorrow"`          | Yes               |
| `"yesterday"`         | Yes               |

### Constant Folding

ConstantFolding is an operator optimization rule in Catalyst that replaces expressions that can be
statically evaluated with their equivalent literal values. The cuDF plugin relies on constant folding
and parts of the query will not be accelerated if
`org.apache.spark.sql.catalyst.optimizer.ConstantFolding` is excluded as a rule.

### long/double to Timestamp
Spark 330+ has an issue when casting a big enough long/double as timestamp, refer to https://issues.apache.org/jira/browse/SPARK-39209.
Spark 330+ throws errors while the cuDF plugin can handle correctly when casting a big enough long/double as timestamp.

## JSON string handling
The 0.5 release introduces the `get_json_object` operation.  The JSON specification only allows
double quotes around strings in JSON data, whereas Spark allows single quotes around strings in JSON
data.  The cuDF plugin `get_json_object` operation on the GPU will return `None` in PySpark or
`Null` in Scala when trying to match a string surrounded by single quotes.  This behavior will be
updated in a future release to more closely match Spark.

If the JSON has a single quote `'` in the path, the GPU query may fail with `ai.rapids.cudf.CudfException`.
More examples are in [issue-12483](https://github.com/NVIDIA/cudf/issues/12483).

## Approximate Percentile

The GPU implementation of `approximate_percentile` uses
[t-Digests](https://arxiv.org/abs/1902.04023) which have high accuracy, particularly near the tails of a
distribution. The results are not bit-for-bit identical with the Apache Spark implementation of
`approximate_percentile`. This feature is enabled by default and can be disabled by setting
`spark.cudf.sql.expression.ApproximatePercentile=false`.

## Conditionals and operations with side effects (ANSI mode)

In Apache Spark condition operations like `if`, `coalesce`, and `case/when` lazily evaluate
their parameters on a row by row basis. On the GPU it is generally more efficient to
evaluate the parameters regardless of the condition and then select which result to return
based on the condition. This is fine so long as there are no side effects caused by evaluating
a parameter. For most expressions in Spark this is true, but in ANSI mode many expressions can
throw exceptions, like for the `Add` expression if an overflow happens. This is also true of
UDFs, because by their nature they are user defined and can have side effects like throwing
exceptions.

Currently, the cuDF plugin
[assumes that there are no side effects](https://github.com/NVIDIA/cudf-spark/issues/3849).
This can result it situations, specifically in ANSI mode, where the cuDF plugin will
always throw an exception, but Spark on the CPU will not.  For example:

```scala
spark.conf.set("spark.sql.ansi.enabled", "true")

Seq(0L, Long.MaxValue).toDF("val")
    .repartition(1) // The repartition makes Spark not optimize selectExpr away
    .selectExpr("IF(val > 1000, null, val + 1) as ret")
    .show()
```

If the above example is run on the CPU you will get a result like.
```
+----+
| ret|
+----+
|   1|
|null|
+----+
```

But if it is run on the GPU an overflow exception is thrown. As was explained before this
is because the cuDF plugin will evaluate both `val + 1` and `null` regardless of
the result of the condition. In some cases you can work around this. The above example
could be re-written so the `if` happens before the `Add` operation.

```scala
Seq(0L, Long.MaxValue).toDF("val")
    .repartition(1) // The repartition makes Spark not optimize selectExpr away
    .selectExpr("IF(val > 1000, null, val) + 1 as ret")
    .show()
```

But this is not something that can be done generically and requires inner knowledge about
what can trigger a side effect.

## HyperLogLogPlusPlus(approx_count_distinct)
Spark supports a precision range [4, Infinity). GPU supports a precision range: [5, 14].
The precision formula from rsd parameter is:
```scala
Math.ceil(2.0d * Math.log(1.106d / rsd) / Math.log(2.0d)).toInt
```
The `rsd` is abbreviation of relative standard deviation.
