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

import java.io.ByteArrayOutputStream

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.sql.internal.SQLConf

class RapidsConfSuite extends AnyFunSuite {

  for (strategy <- Seq("INNER_SORT_WITH_POST", "inner_sort_with_post", "Inner_Sort_With_Post")) {
    test(s"join strategy $strategy aliases INNER_HASH_WITH_POST") {
      val key = RapidsConf.JOIN_STRATEGY.key
      val targetSize = 1024L
      val expected = new RapidsConf(Map(key -> "INNER_HASH_WITH_POST"))
        .getJoinOptions(targetSize)

      assert(new RapidsConf(Map(key -> strategy)).getJoinOptions(targetSize) == expected)

      val sqlConf = new SQLConf()
      sqlConf.setConfString(key, strategy)
      assert(RapidsConf.getJoinOptions(sqlConf, targetSize) == expected)
    }
  }

  test("config version metadata is included in table help") {
    var registered: Option[ConfEntry[_]] = None
    val entry = new ConfBuilder("spark.rapids.test.versioned", e => registered = Some(e))
      .doc("test doc")
      .sinceVersion("26.08")
      .stringConf
      .createWithDefault("enabled")

    assert(registered.contains(entry))
    // A legacy name passed to the builder is registered under its canonical name.
    assertResult("spark.cudf.test.versioned")(entry.key)
    assertResult("26.08")(entry.versionInfo.sinceVersion)

    val out = new ByteArrayOutputStream()
    Console.withOut(out) {
      entry.help(asTable = true)
    }

    assertResult(
      "<a name=\"test.versioned\"></a>spark.cudf.test.versioned|" +
        "test doc|enabled|Runtime|26.08\n") {
      out.toString("UTF-8")
    }
  }

  test("config version metadata defaults to history lookup") {
    val entry = new ConfBuilder("spark.rapids.sql.enabled", _ => ())
      .doc("test doc")
      .booleanConf
      .createWithDefault(false)

    assertResult("0.1.0")(entry.versionInfo.sinceVersion)
  }

  test("unknown config version metadata remains explicit") {
    val entry = new ConfBuilder("spark.rapids.test.unknown", _ => ())
      .doc("test doc")
      .booleanConf
      .createWithDefault(false)

    assertResult(ConfVersionInfo.UNKNOWN_VERSION)(entry.versionInfo.sinceVersion)
  }

  test("RapidsConf SparkConf getters resolve defaults, legacy aliases, and canonical precedence") {
    val sparkConf = new SparkConf(false)
    assertResult(RapidsConf.PARTIAL_FILE_BUFFER_INITIAL_SIZE.defaultValue) {
      RapidsConf.getPartialFileBufferInitialSize(sparkConf)
    }
    assertResult(RapidsConf.PARTIAL_FILE_BUFFER_MAX_SIZE.defaultValue) {
      RapidsConf.getPartialFileBufferMaxSize(sparkConf)
    }
    assertResult(RapidsConf.PARTIAL_FILE_BUFFER_MEMORY_THRESHOLD.defaultValue) {
      RapidsConf.getPartialFileBufferMemoryThreshold(sparkConf)
    }
    assertResult(None) {
      RapidsConf.getTestIoEncryption(sparkConf)
    }

    sparkConf.set(RapidsConf.PARTIAL_FILE_BUFFER_INITIAL_SIZE.legacyKey, "2m")
    sparkConf.set(RapidsConf.PARTIAL_FILE_BUFFER_MAX_SIZE.legacyKey, "16m")
    sparkConf.set(RapidsConf.PARTIAL_FILE_BUFFER_MEMORY_THRESHOLD.legacyKey, "0.4")
    sparkConf.set(RapidsConf.TEST_IO_ENCRYPTION.legacyKey, "true")
    assertResult(2L * 1024 * 1024)(RapidsConf.getPartialFileBufferInitialSize(sparkConf))
    assertResult(16L * 1024 * 1024)(RapidsConf.getPartialFileBufferMaxSize(sparkConf))
    assertResult(0.4)(RapidsConf.getPartialFileBufferMemoryThreshold(sparkConf))
    assertResult(Some(true))(RapidsConf.getTestIoEncryption(sparkConf))

    sparkConf.set(RapidsConf.PARTIAL_FILE_BUFFER_INITIAL_SIZE.key, "4m")
    sparkConf.set(RapidsConf.TEST_IO_ENCRYPTION.key, "false")
    assertResult(4L * 1024 * 1024)(RapidsConf.getPartialFileBufferInitialSize(sparkConf))
    assertResult(Some(false))(RapidsConf.getTestIoEncryption(sparkConf))

    // Invalid canonical value takes precedence over a valid legacy alias (never falls back).
    sparkConf.set(RapidsConf.PARTIAL_FILE_BUFFER_INITIAL_SIZE.key, "not-a-size")
    assertThrows[IllegalArgumentException] {
      RapidsConf.getPartialFileBufferInitialSize(sparkConf)
    }
    sparkConf.set(RapidsConf.TEST_IO_ENCRYPTION.key, "not-a-bool")
    assertThrows[IllegalArgumentException] {
      RapidsConf.getTestIoEncryption(sparkConf)
    }
  }

  test("SQLConf direct helpers match RapidsConf across legacy and canonical keys") {
    val sqlConf = new SQLConf()
    def assertParity(): Unit = {
      val rc = new RapidsConf(sqlConf)
      assertResult(TableCompressionCodec.makeCodecConfig(rc)) {
        TableCompressionCodec.makeCodecConfig(sqlConf)
      }
      assertResult(rc.isSqlExecuteOnGPU)(RapidsConf.isSqlExecuteOnGPU(sqlConf))
      assertResult(rc.isTestEnabled)(RapidsConf.isTestEnabled(sqlConf))
      assertResult(rc.isUdfCompilerEnabled)(RapidsConf.isUdfCompilerEnabled(sqlConf))
      assertResult(rc.get(com.nvidia.spark.rapids.python.PythonConfEntries.PYTHON_GPU_ENABLED)) {
        RapidsConf.isPythonGpuEnabled(sqlConf)
      }
      assertResult(rc.isAcceleratedColumnarToRowEnabled) {
        RapidsConf.isAcceleratedColumnarToRowEnabled(sqlConf)
      }
      assertResult(rc.isR2cRetryEnabled)(RapidsConf.isR2cRetryEnabled(sqlConf))
      assertResult(rc.shuffleManagerEnabled)(RapidsConf.isShuffleManagerEnabled(sqlConf))
      assertResult(RapidsConf.RapidsShuffleManagerMode.withName(rc.shuffleManagerMode)) {
        RapidsConf.getShuffleManagerMode(sqlConf)
      }
      assertResult(rc.shuffleKudoGpuSerializerEnabled) {
        RapidsConf.isShuffleKudoGpuSerializerEnabled(sqlConf)
      }
      assertResult(rc.gpuTargetBatchSizeBytes)(RapidsConf.getGpuTargetBatchSizeBytes(sqlConf))
      assertResult(rc.shuffleCompressionMaxBatchMemory) {
        RapidsConf.getShuffleCompressionMaxBatchMemory(sqlConf)
      }
      assertResult(rc.shuffleParitioningMaxCpuBatchSize) {
        RapidsConf.getShufflePartitioningMaxCpuBatchSize(sqlConf)
      }
      assertResult(rc.useArrowCopyOptimization)(RapidsConf.getUseArrowCopyOptimization(sqlConf))
      assertResult(rc.hostColumnarToGpuReleaseSemaphore) {
        RapidsConf.getHostColumnarToGpuReleaseSemaphore(sqlConf)
      }
      assertResult(rc.deltaDvWriteMaxFilesInFlightPerTask) {
        RapidsConf.getDeltaDvWriteMaxFilesInFlightPerTask(sqlConf)
      }
    }

    assertParity()

    sqlConf.setConfString(RapidsConf.SHUFFLE_COMPRESSION_LZ4_CHUNK_SIZE.legacyKey, "128k")
    sqlConf.setConfString(RapidsConf.SHUFFLE_COMPRESSION_ZSTD_CHUNK_SIZE.key, "256k")
    sqlConf.setConfString(RapidsConf.SHUFFLE_COMPRESSION_MAX_BATCH_MEMORY.legacyKey, "8m")
    sqlConf.setConfString(RapidsConf.SHUFFLE_PARTITIONING_MAX_CPU_BATCH_SIZE.legacyKey, "4m")
    sqlConf.setConfString(RapidsConf.GPU_BATCH_SIZE_BYTES.legacyKey, "16m")
    sqlConf.setConfString(RapidsConf.SQL_MODE.legacyKey, "explainonly")
    sqlConf.setConfString(RapidsConf.TEST_CONF.legacyKey, "true")
    sqlConf.setConfString(RapidsConf.UDF_COMPILER_ENABLED.legacyKey, "true")
    sqlConf.setConfString(
      com.nvidia.spark.rapids.python.PythonConfEntries.PYTHON_GPU_ENABLED.legacyKey, "true")
    sqlConf.setConfString(RapidsConf.ACCELERATED_COLUMNAR_TO_ROW_ENABLED.legacyKey, "false")
    sqlConf.setConfString(RapidsConf.ENABLE_R2C_RETRY.legacyKey, "false")
    sqlConf.setConfString(RapidsConf.SHUFFLE_MANAGER_ENABLED.legacyKey, "false")
    sqlConf.setConfString(RapidsConf.SHUFFLE_MANAGER_MODE.legacyKey, "UCX")
    sqlConf.setConfString(RapidsConf.SHUFFLE_KUDO_SERIALIZER_ENABLED.legacyKey, "true")
    sqlConf.setConfString(RapidsConf.SHUFFLE_KUDO_WRITE_MODE.legacyKey, "GPU")
    sqlConf.setConfString(RapidsConf.USE_ARROW_OPT.legacyKey, "false")
    sqlConf.setConfString(RapidsConf.HOST_COLUMNAR_TO_GPU_RELEASE_SEMAPHORE.legacyKey, "true")
    sqlConf.setConfString(RapidsConf.DELTA_DV_WRITE_MAX_FILES_IN_FLIGHT_PER_TASK.legacyKey, "7")
    assertParity()
    assert(!RapidsConf.isSqlExecuteOnGPU(sqlConf))
    assertResult(RapidsConf.RapidsShuffleManagerMode.UCX)(RapidsConf.getShuffleManagerMode(sqlConf))
    assert(RapidsConf.isShuffleKudoGpuSerializerEnabled(sqlConf))
    assertResult(7)(RapidsConf.getDeltaDvWriteMaxFilesInFlightPerTask(sqlConf))

    sqlConf.setConfString(RapidsConf.SQL_MODE.key, "executeongpu")
    sqlConf.setConfString(RapidsConf.SHUFFLE_MANAGER_ENABLED.key, "true")
    sqlConf.setConfString(RapidsConf.SHUFFLE_MANAGER_MODE.key, "MULTITHREADED")
    sqlConf.setConfString(RapidsConf.SHUFFLE_KUDO_WRITE_MODE.key, "CPU")
    sqlConf.setConfString(RapidsConf.DELTA_DV_WRITE_MAX_FILES_IN_FLIGHT_PER_TASK.key, "12")
    assertParity()
    assert(RapidsConf.isSqlExecuteOnGPU(sqlConf))
    assertResult(RapidsConf.RapidsShuffleManagerMode.MULTITHREADED) {
      RapidsConf.getShuffleManagerMode(sqlConf)
    }
    assert(!RapidsConf.isShuffleKudoGpuSerializerEnabled(sqlConf))
    assertResult(12)(RapidsConf.getDeltaDvWriteMaxFilesInFlightPerTask(sqlConf))
  }
}
