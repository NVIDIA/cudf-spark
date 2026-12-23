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

package com.nvidia.spark.rapids

import com.nvidia.spark.rapids.Arm.withResource
import org.apache.hadoop.conf.Configuration
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.types.StructType

class OrcCombineSuite extends AnyFunSuite {

  private def newReader(
      ignoreCorruptFiles: Boolean = false,
      queryUsesInputFile: Boolean = false,
      combineThresholdSize: Long = 1L << 20): MultiFileCloudOrcPartitionReader = {
    val emptySchema = new StructType()
    new MultiFileCloudOrcPartitionReader(
      conf = new Configuration(false),
      fileIO = null,
      files = Array.empty,
      dataSchema = emptySchema,
      readDataSchema = emptySchema,
      partitionSchema = emptySchema,
      maxReadBatchSizeRows = 1000,
      maxReadBatchSizeBytes = 1L << 20,
      targetBatchSizeBytes = 1L << 20,
      maxGpuColumnSizeBytes = 1L << 20,
      useChunkedReader = false,
      maxChunkedReaderMemoryUsageSizeBytes = 0,
      skipReadEstimate = false,
      poolConf = new ThreadPoolConfBuilder(1, false, 0, 0, false).build(),
      maxNumFileProcessed = 1,
      debugDumpPrefix = None,
      debugDumpAlways = false,
      filters = Array.empty,
      filterHandler = null,
      execMetrics = Map.empty,
      ignoreMissingFiles = false,
      ignoreCorruptFiles = ignoreCorruptFiles,
      queryUsesInputFile = queryUsesInputFile,
      keepReadsInOrder = true,
      combineConf = CombineConf(combineThresholdSize, 0))
  }

  test("canUseCombine honors ignoreCorruptFiles, queryUsesInputFile, and threshold") {
    withResource(newReader()) { reader =>
      assert(reader.canUseCombine)
    }
    withResource(newReader(ignoreCorruptFiles = true)) { reader =>
      assert(!reader.canUseCombine)
    }
    withResource(newReader(queryUsesInputFile = true)) { reader =>
      assert(!reader.canUseCombine)
    }
    withResource(newReader(combineThresholdSize = 0L)) { reader =>
      assert(!reader.canUseCombine)
    }
  }
}
