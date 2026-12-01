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

package org.apache.iceberg.shaded.org.apache.parquet.hadoop;

import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;

final class GpuParquetMetadataRequest {
  final ColumnChunkMetaData column;
  final long offset;
  final long limit;
  final int initial;

  GpuParquetMetadataRequest(ColumnChunkMetaData column, long offset, long limit, int initial) {
    this.column = column;
    this.offset = offset;
    this.limit = limit;
    this.initial = initial;
  }
}
