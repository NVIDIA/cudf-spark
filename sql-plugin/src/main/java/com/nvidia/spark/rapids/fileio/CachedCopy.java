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
import java.nio.channels.SeekableByteChannel;

final class CachedCopy implements AutoCloseable {
  final SeekableByteChannel channel;
  final long length;
  final long outputOffset;

  CachedCopy(SeekableByteChannel channel, long length, long outputOffset) {
    this.channel = channel;
    this.length = length;
    this.outputOffset = outputOffset;
  }

  @Override
  public void close() throws IOException {
    channel.close();
  }
}
