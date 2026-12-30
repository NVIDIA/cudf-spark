---
layout: page
title: Shuffle Metrics
nav_order: 15
parent: Developer Overview
---
# Shuffle Metrics: SparkRapidsShuffleDiskSavingsEvent

When using MULTITHREADED shuffle mode with `spark.cudf.shuffle.multithreaded.skipMerge=true`, the
NVIDIA cuDF plugin for Apache Spark emits `SparkRapidsShuffleDiskSavingsEvent` to the Spark event
log.  This document explains how to interpret and aggregate these events.

## Event Format

The driver logs each executor's reported cleanup measurements for its published map outputs.
A shuffle can have multiple events. An executor that only published empty outputs reports zero
bytes; an executor without a measurement does not produce an event. In particular, a missing event
does not imply zero bytes or prove that the executor did not participate. The event has no executor
or task attempt ID, so it cannot establish complete coverage or identify retries.

Event format in eventlog (JSON):
```json
{"Event":"com.nvidia.spark.rapids.SparkRapidsShuffleDiskSavingsEvent",
 "shuffleId":0,"bytesFromMemory":7868,"bytesFromDisk":0}
```

## Why Custom Events Instead of Task Metrics

Spark task metrics are committed when a task completes. However, shuffle data lifecycle
extends beyond task completion - buffers may be spilled to disk after a task finishes but
before the shuffle data is read. The final `bytesFromMemory` vs `bytesFromDisk` statistics
can only be determined when shuffle cleanup occurs (after the SQL query completes), at
which point task metrics are no longer updatable.

## Field Descriptions

| Field | Description |
|-------|-------------|
| `shuffleId` | The Spark shuffle ID |
| `bytesFromMemory` | Bytes kept in memory and never written to disk (actual disk I/O savings) |
| `bytesFromDisk` | Bytes spilled or written directly to disk |

For the covered outputs, `bytesFromMemory + bytesFromDisk` is the total measured volume, while
`bytesFromMemory` alone is the measured disk savings. Do not equate event totals with the Spark task
metrics for an application: the events may not cover all outputs, and task metrics track attempts.

## Aggregating Events

To get application-wide totals from an eventlog:

```bash
grep "SparkRapidsShuffleDiskSavingsEvent" eventlog | \
  jq -s '{
    totalBytesFromMemory: (map(.bytesFromMemory) | add),
    totalBytesFromDisk: (map(.bytesFromDisk) | add),
    diskSavingsBytes: (map(.bytesFromMemory) | add)
  }'
```

## Timing Considerations

The cleanup mechanism uses a polling model where executors poll the driver every 1 second.
For short-running applications or scripts, the session may exit before executors have a
chance to poll and report their statistics.

To give executors more time to report, add a short delay before exiting. This does not guarantee
that all events are captured:

```scala
// After your last query completes
Thread.sleep(2000)  // Wait for executor cleanup polling
spark.stop()
```

For long-running applications or interactive sessions (spark-shell, notebooks), this is
typically not an issue as there is enough time between queries for cleanup to complete.
