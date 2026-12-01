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

import java.io.IOException;
import java.nio.ByteBuffer;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile;
import com.nvidia.spark.rapids.iceberg.parquet.converter.ToIcebergShaded;
import com.nvidia.spark.rapids.parquet.HMBInputFile;
import org.apache.iceberg.parquet.GpuParquetIO;
import org.apache.iceberg.shaded.org.apache.parquet.io.SeekableInputStream;

/** Serves the cached footer at file offsets, opening a native stream only for other reads. */
final class GpuParquetFooterInputStream extends SeekableInputStream {
  private final IcebergInputFile inputFile;
  private final long footerStart;
  private SeekableInputStream footer;
  private SeekableInputStream source;
  private long position;
  private boolean closed;

  GpuParquetFooterInputStream(IcebergInputFile inputFile, HostMemoryBuffer buffer)
      throws IOException {
    this.inputFile = inputFile;
    // The cached buffer contains a synthetic leading MAGIC followed by the actual file tail.
    footerStart = inputFile.getLength() - buffer.getLength();
    footer = ToIcebergShaded.shade(new HMBInputFile(buffer)).newStream();
  }

  void releaseFooter() throws IOException {
    if (footer != null) {
      footer.close();
      footer = null;
    }
  }

  private SeekableInputStream stream() throws IOException {
    if (closed) {
      throw new IOException("Parquet stream is closed");
    }
    if (footer != null && position >= footerStart + ParquetFileWriter.MAGIC.length) {
      footer.seek(position - footerStart);
      return footer;
    }
    if (source == null) {
      source = GpuParquetIO.file(inputFile.getDelegate()).newStream();
    }
    if (source.getPos() != position) {
      source.seek(position);
    }
    return source;
  }

  @Override
  public long getPos() {
    return position;
  }

  @Override
  public void seek(long newPosition) throws IOException {
    if (newPosition < 0) {
      throw new IOException("Negative Parquet stream position: " + newPosition);
    }
    position = newPosition;
  }

  @Override
  public int read() throws IOException {
    int value = stream().read();
    if (value >= 0) {
      ++position;
    }
    return value;
  }

  @Override
  public int read(byte[] bytes, int offset, int length) throws IOException {
    int count = stream().read(bytes, offset, length);
    if (count > 0) {
      position += count;
    }
    return count;
  }

  @Override
  public int read(ByteBuffer buffer) throws IOException {
    int count = stream().read(buffer);
    if (count > 0) {
      position += count;
    }
    return count;
  }

  @Override
  public void readFully(byte[] bytes) throws IOException {
    readFully(bytes, 0, bytes.length);
  }

  @Override
  public void readFully(byte[] bytes, int offset, int length) throws IOException {
    stream().readFully(bytes, offset, length);
    position += length;
  }

  @Override
  public void readFully(ByteBuffer buffer) throws IOException {
    int length = buffer.remaining();
    stream().readFully(buffer);
    position += length;
  }

  @Override
  public void close() throws IOException {
    if (!closed) {
      closed = true;
      try (SeekableInputStream ignored = source) {
        releaseFooter();
      }
    }
  }
}
