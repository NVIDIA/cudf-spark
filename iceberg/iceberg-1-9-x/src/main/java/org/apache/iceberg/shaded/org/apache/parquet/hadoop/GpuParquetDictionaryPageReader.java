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

import org.apache.iceberg.shaded.org.apache.parquet.bytes.ByteBufferAllocator;
import org.apache.iceberg.shaded.org.apache.parquet.column.ColumnDescriptor;
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPage;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData;

/** Keeps Parquet's allocator-owned cache and prevents access after it is released. */
final class GpuParquetDictionaryPageReader extends DictionaryPageReader {
  private final GpuParquetFileReader reader;
  private boolean closed;

  GpuParquetDictionaryPageReader(GpuParquetFileReader reader, BlockMetaData block,
      ByteBufferAllocator allocator) {
    super(reader, block, allocator);
    this.reader = reader;
  }

  @Override
  public DictionaryPage readDictionaryPage(ColumnDescriptor column) {
    reader.checkOpen();
    if (closed) {
      throw new IllegalArgumentException("Parquet dictionary reader is closed");
    }
    return super.readDictionaryPage(column);
  }

  boolean isClosed() {
    return closed;
  }

  @Override
  public void close() {
    if (!closed) {
      closed = true;
      super.close();
    }
  }
}
