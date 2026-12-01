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

import java.util.Objects;

import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnPath;

final class GpuParquetColumnKey {
  private final int rowGroupOrdinal;
  private final long startingPos;
  private final ColumnPath path;

  GpuParquetColumnKey(ColumnChunkMetaData column) {
    rowGroupOrdinal = column.getRowGroupOrdinal();
    startingPos = column.getStartingPos();
    path = column.getPath();
  }

  @Override
  public boolean equals(Object other) {
    if (!(other instanceof GpuParquetColumnKey)) {
      return false;
    }
    GpuParquetColumnKey that = (GpuParquetColumnKey) other;
    return rowGroupOrdinal == that.rowGroupOrdinal && startingPos == that.startingPos &&
        path.equals(that.path);
  }

  @Override
  public int hashCode() {
    return Objects.hash(rowGroupOrdinal, startingPos, path);
  }
}
