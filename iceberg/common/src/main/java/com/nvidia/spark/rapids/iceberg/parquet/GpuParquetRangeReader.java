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

package com.nvidia.spark.rapids.iceberg.parquet;

import java.io.Closeable;
import java.io.EOFException;
import java.io.IOException;
import java.util.Collections;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange;
import com.nvidia.spark.rapids.jni.fileio.SeekableInputStream;
import com.nvidia.spark.rapids.parquet.ParquetFooterUtils;

/** Reads validated metadata byte ranges through PerfIO or a reused fallback stream. */
final class GpuParquetRangeReader implements Closeable {
  private final IcebergInputFile inputFile;
  private final boolean reuseStream;
  private boolean fileLengthLoaded;
  private long fileLength;
  private SeekableInputStream stream;

  GpuParquetRangeReader(IcebergInputFile inputFile) {
    this(inputFile, false);
  }

  GpuParquetRangeReader(IcebergInputFile inputFile, boolean reuseStream) {
    this.inputFile = inputFile;
    this.reuseStream = reuseStream;
  }

  long getFileLength() throws IOException {
    if (!fileLengthLoaded) {
      fileLength = inputFile.getLength();
      fileLengthLoaded = true;
    }
    return fileLength;
  }

  long rangeEnd(long offset, long length) throws IOException {
    long size = getFileLength();
    if (offset < 0 || length <= 0 || length > size || offset > size - length) {
      throw new IOException("Invalid Parquet metadata range: " + offset + " + " + length +
          " in " + size + " bytes");
    }
    return offset + length;
  }

  byte[] readRange(long offset, int length) throws IOException {
    rangeEnd(offset, length);
    if (reuseStream && inputFile.getClass() == IcebergInputFile.class) {
      return readFromStream(offset, length);
    }
    try (HostMemoryBuffer output = HostMemoryBuffer.allocate(length)) {
      inputFile.readVectored(output, Collections.singletonList(new CopyRange(offset, length, 0)));
      return ParquetFooterUtils.readBytesFromBuffer(output, 0, length);
    }
  }

  private byte[] readFromStream(long offset, int length) throws IOException {
    if (stream == null) {
      stream = inputFile.open();
    }
    if (stream.getPos() != offset) {
      stream.seek(offset);
    }
    byte[] bytes = new byte[length];
    int total = 0;
    while (total < length) {
      int read = stream.read(bytes, total, length - total);
      if (read < 0) {
        throw new EOFException("Unexpected end of stream at " + (offset + total));
      }
      if (read == 0) {
        throw new IOException("No progress reading stream at " + (offset + total));
      }
      total += read;
    }
    return bytes;
  }

  @Override
  public void close() throws IOException {
    if (stream != null) {
      SeekableInputStream toClose = stream;
      stream = null;
      toClose.close();
    }
  }
}
