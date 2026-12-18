/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.nvidia.spark.rapids.parquet

/**
 * The row groups that survive pruning. `releaseSemaphoreBeforeHostFetch` when pruning took the GPU
 * semaphore only to compare dictionary pages, so the semaphore is released if the column chunks
 * then go to host memory, and kept if they are read straight to the device.
 */
private[parquet] case class SelectedRowGroups(
    rowGroups: Array[Int],
    releaseSemaphoreBeforeHostFetch: Boolean)
