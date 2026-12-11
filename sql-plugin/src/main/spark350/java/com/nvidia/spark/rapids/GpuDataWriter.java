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
/*** spark-rapids-shim-json-lines
{"spark":["350","400","420"],"carryForward":"all"}
{"spark":["410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package com.nvidia.spark.rapids;

import java.io.IOException;

import org.apache.spark.sql.connector.write.DataWriter;
import org.apache.spark.sql.vectorized.ColumnarBatch;

/** Spark-facing contract for GPU data writers. */
public interface GpuDataWriter extends DataWriter<ColumnarBatch> {
  @Override
  void write(ColumnarBatch record) throws IOException;

  /**
   * Writes a batch of records with associated row metadata.
   *
   * <p>Unlike {@link #write(ColumnarBatch)} and {@link GpuDeltaWriter}, implementations borrow
   * both {@code metadata} and {@code record} and leave closing them to the caller.
   */
  default void write(ColumnarBatch metadata, ColumnarBatch record) throws IOException {
    throw new UnsupportedOperationException("Writing records with metadata is not supported");
  }
}
