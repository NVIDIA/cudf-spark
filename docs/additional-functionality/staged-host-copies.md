---
layout: page
title: Staged host copies
nav_order: 31
parent: Additional Functionality
---

# Staged host copies

The plugin can copy eligible non-pinned host buffers through a fixed set of pinned
staging buffers. This is an opt-in, experimental copy policy. It uses existing cuDF
APIs and does not require a separate JNI change.

Enable it in executor JVM options before the plugin initializes:

```text
spark.executor.extraJavaOptions=-Dai.rapids.cudf.pageable.staged.copy.enabled=true
```

For local Spark execution, set the same property in the driver JVM options. Preserve
any other JVM options needed by the application.

The existing JVM properties below control staging. The prefix for every property
is `ai.rapids.cudf.pageable.staged.copy.`.

| Suffix | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | Enable the staging service. |
| `disabled` | `false` | Disable the service even when `enabled` is true. |
| `h2d.disabled` | `false` | Disable host-to-device staging. |
| `d2h.disabled` | `false` | Disable device-to-host staging. |
| `threads` | `8` | Number of copy workers and pinned staging buffers. |
| `chunk.bytes` | `67108864` (64 MiB) | Capacity of each pinned staging buffer. |
| `min.bytes` | `16777216` (16 MiB) | Minimum request size eligible for staging. |

The default reservation is **512 MiB per executor** (eight 64 MiB buffers), allocated
from `spark.cudf.memory.pinnedPool.size` at initialization. Startup fails if the
pinned pool cannot supply all staging buffers; they never silently fall back to
pageable memory. Any remaining pinned pool capacity is available for ordinary
host allocations. Size the pageable pool independently with
`spark.cudf.memory.pageablePool.size`.

Staging recognizes both pageable-pool allocations and raw pageable overflow
allocations made by the plugin host allocator. Pinned buffers take the direct copy
path. Buffers with unknown allocation provenance, including external buffers, also
use direct copies. Native reader transfers performed internally by cuDF are not
routed through this pipeline.

Small requests bypass staging to avoid worker and synchronization overhead. On an
asynchronous copy API, this fallback preserves stream ordering without adding a
per-buffer synchronization. Callers must retain source and destination owners until
stream completion. Staged copies may block and finish their CPU work before
returning; this is compatible with the same caller lifetime contract. Synchronous
copy APIs continue to finish before returning.

The cutoff is a starting point, not a universal performance optimum. Large
transfers may benefit from overlapping CPU copies and GPU transfers; small requests
and workloads limited by other resources may not benefit. Compare with staging
disabled using the same pageable pool and account for ordinary pinned allocations
when interpreting results.
