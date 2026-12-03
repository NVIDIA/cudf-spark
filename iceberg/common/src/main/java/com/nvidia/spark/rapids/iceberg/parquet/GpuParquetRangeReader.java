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

import java.io.IOException;
import java.util.Collections;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange;

/** Reads validated metadata byte ranges into a HostMemoryBuffer through RapidsInputFile. */
final class GpuParquetRangeReader {
  private final IcebergInputFile inputFile;

  GpuParquetRangeReader(IcebergInputFile inputFile) {
    this.inputFile = inputFile;
  }

  long getFileLength() throws IOException {
    return inputFile.getLength();
  }

  long rangeEnd(long offset, long length) throws IOException {
    long size = inputFile.getLength();
    if (offset < 0 || length <= 0 || length > size || offset > size - length) {
      throw new IOException("Invalid Parquet metadata range: " + offset + " + " + length +
          " in " + size + " bytes");
    }
    return offset + length;
  }

  HostMemoryBuffer readRange(long offset, int length) throws IOException {
    rangeEnd(offset, length);
    HostMemoryBuffer output = HostMemoryBuffer.allocate(length);
    try {
      inputFile.readVectored(output, Collections.singletonList(new CopyRange(offset, length, 0)));
      return output;
    } catch (Throwable failure) {
      output.close();
      throw failure;
    }
  }
}
