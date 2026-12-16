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

package com.nvidia.spark.rapids.fileio;

import java.io.IOException;
import java.util.List;
import java.util.OptionalLong;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange;

/**
 * Columnar file reader abstraction for reading framed/parsed file footers and logical byte chunks.
 *
 * @param <F> parsed footer type for the columnar format (e.g. ParquetMetadata or OrcTail)
 */
public interface ColumnarInputFile<F> {

  default String path() {
    return rawInputFile().path();
  }

  default long getLength() throws IOException {
    return rawInputFile().getLength();
  }

  default OptionalLong getLastModificationTime() throws IOException {
    return rawInputFile().getLastModificationTime();
  }

  /** Underlying storage input file (used by {@code FileCache} for path/stat metadata). */
  RapidsInputFile rawInputFile();

  /** Reads the serialized format-framed footer bytes into a caller-owned buffer. */
  HostMemoryBuffer readFooterBuffer() throws IOException;

  /** Parses the serialized footer bytes produced by {@code readFooterBuffer()} into {@code F}. */
  F parseFooter(HostMemoryBuffer footerBuffer) throws IOException;

  /** Reads and parses the file footer, hitting {@code FileCache} when wrapped in cache. */
  default F readFooter() throws IOException {
    try (HostMemoryBuffer buffer = readFooterBuffer()) {
      return parseFooter(buffer);
    }
  }

  /** Reads logical byte ranges into {@code output} at their specified output offsets. */
  void readChunks(HostMemoryBuffer output, List<CopyRange> ranges) throws IOException;
}
