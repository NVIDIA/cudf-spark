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

import java.io.ByteArrayInputStream;

final class GpuParquetHeaderInput extends ByteArrayInputStream {
  private boolean exhausted;

  GpuParquetHeaderInput(byte[] bytes) {
    super(bytes);
  }

  int position() {
    return pos;
  }

  boolean isExhausted() {
    return exhausted;
  }

  @Override
  public int read() {
    int result = super.read();
    if (result < 0) {
      exhausted = true;
    }
    return result;
  }

  @Override
  public int read(byte[] out, int offset, int length) {
    int result = super.read(out, offset, length);
    if (result < 0 && length > 0) {
      exhausted = true;
    }
    return result;
  }
}
