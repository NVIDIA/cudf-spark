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

import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.math.BigInteger

import ai.rapids.cudf.{ColumnVector, DType, Table}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsConf.ShuffleKudoMode
import com.nvidia.spark.rapids.jni.RmmSpark
import com.nvidia.spark.rapids.jni.kudo.{KudoSerializer, LshfShuffle}
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.GpuShuffleEnv
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.types.{ArrayType, DataType, DecimalType, DoubleType, IntegerType, LongType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuLshfShuffleSuite extends AnyFunSuite with BeforeAndAfterEach {

  override def afterEach(): Unit = {
    super.afterEach()
    TrampolineUtil.cleanupAnyExistingSession()
  }

  private val flatTypes: Array[DataType] = Array(
    IntegerType, LongType, DoubleType, StringType, StringType, DecimalType(38, 2))

  private def buildFlatBatch(numRows: Int): ColumnarBatch = {
    val ints = new Array[java.lang.Integer](numRows)
    val longs = new Array[java.lang.Long](numRows)
    val doubles = new Array[java.lang.Double](numRows)
    val lowStrs = new Array[String](numRows)
    val highStrs = new Array[String](numRows)
    val dec128 = new Array[BigInteger](numRows)

    var i = 0
    while (i < numRows) {
      ints(i) = if (i % 7 == 0) null else Integer.valueOf(10000 + (i % 200))
      longs(i) = if (i == 0) java.lang.Long.valueOf(Long.MinValue)
        else if (i == 1) java.lang.Long.valueOf(Long.MaxValue)
        else java.lang.Long.valueOf(1000000L + i)
      doubles(i) = java.lang.Double.valueOf((i % 50) * 0.25)
      lowStrs(i) = if (i % 11 == 0) null else s"CAT_${i % 10}"
      highStrs(i) = if (i % 13 == 0) null
        else s"compressible_lshf_payload_row_${i}_suffix_data"
      dec128(i) = if (i % 9 == 0) null else BigInteger.valueOf(i * 123L - 50000L)
      i += 1
    }

    withResource(ColumnVector.fromBoxedInts(ints: _*)) { c0 =>
      withResource(ColumnVector.fromBoxedLongs(longs: _*)) { c1 =>
        withResource(ColumnVector.fromBoxedDoubles(doubles: _*)) { c2 =>
          buildBatchFromCols(c0, c1, c2, lowStrs, highStrs, dec128)
        }
      }
    }
  }

  private def buildBatchFromCols(
      c0: ColumnVector,
      c1: ColumnVector,
      c2: ColumnVector,
      lowStrs: Array[String],
      highStrs: Array[String],
      dec128: Array[BigInteger]): ColumnarBatch = {
    withResource(ColumnVector.fromStrings(lowStrs: _*)) { c3 =>
      withResource(ColumnVector.fromStrings(highStrs: _*)) { c4 =>
        withResource(ColumnVector.decimalFromBigInt(-2, dec128: _*)) { c5 =>
          withResource(new Table(c0, c1, c2, c3, c4, c5)) { tbl =>
            GpuColumnVector.from(tbl, flatTypes)
          }
        }
      }
    }
  }

  private def compareBatches(expected: ColumnarBatch, actual: ColumnarBatch): Unit = {
    assertResult(expected.numRows())(actual.numRows())
    assertResult(expected.numCols())(actual.numCols())
    val expCols = GpuColumnVector.extractBases(expected)
    val actCols = GpuColumnVector.extractBases(actual)
    expCols.zip(actCols).foreach { case (e, a) =>
      withResource(e.equalToNullAware(a)) { cmp =>
        withResource(cmp.all()) { allEq =>
          assert(allEq.getBoolean)
        }
      }
    }
  }

  private def serializeKudoFrames(
      slicedPartitions: Array[ColumnarBatch],
      dataTypes: Array[DataType]): Array[Byte] = {
    val bos = new ByteArrayOutputStream()
    val metrics = Map[String, GpuMetric]().withDefaultValue(NoopMetric)
    val ser = new GpuColumnarBatchSerializer(metrics, dataTypes, ShuffleKudoMode.GPU, true, false)
    withResource(ser.newInstance().serializeStream(bos)) { stream =>
      slicedPartitions.foreach { batch =>
        stream.writeKey(0)
        stream.writeValue(batch)
      }
    }
    bos.toByteArray
  }

  private def deserializeToKudoColumns(
      bytes: Array[Byte],
      dataTypes: Array[DataType]): Array[KudoSerializedTableColumn] = {
    val metrics = Map[String, GpuMetric]().withDefaultValue(NoopMetric)
    val ser = new GpuColumnarBatchSerializer(metrics, dataTypes, ShuffleKudoMode.GPU, true, false)
    val dis = ser.newInstance().deserializeStream(new ByteArrayInputStream(bytes))
    dis.asKeyValueIterator.map { case (_, v) =>
      val cb = v.asInstanceOf[ColumnarBatch]
      cb.column(0).asInstanceOf[KudoSerializedTableColumn]
    }.toArray
  }

  private def sliceInSession(
      batch: ColumnarBatch,
      partIndices: Array[Int]): Array[ColumnarBatch] = {
    val gp = new GpuPartitioning {
      override val numPartitions: Int = partIndices.length
    }
    GpuColumnVector.incRefCounts(batch)
    val cols = GpuColumnVector.extractColumns(batch)
    gp.sliceInternalGpuOrCpuAndClose(batch.numRows(), partIndices, cols).map(_._1)
  }

  test("kudo LSHF auto-enables GPU write and roundtrips cleanly") {
    val conf = new SparkConf()
      .set(RapidsConf.SHUFFLE_KUDO_SERIALIZER_ENABLED.key, "true")
      .set(RapidsConf.SHUFFLE_KUDO_READ_MODE.key, "GPU")
      .set(RapidsConf.SHUFFLE_KUDO_COMPRESSION_CODEC.key, "lshf")
      .set(RapidsConf.SHUFFLE_KUDO_LSHF_MIN_ROWS.key, "0")
      .set(RapidsConf.SHUFFLE_KUDO_LSHF_MIN_BYTES.key, "0")

    TestUtils.withGpuSparkSession(conf) { _ =>
      val rConf = new RapidsConf(SQLConf.get)
      assert(rConf.shuffleKudoLshfEnabled)
      assert(rConf.effectiveShuffleKudoWriteMode == ShuffleKudoMode.GPU)
      assert(rConf.shuffleKudoGpuSerializerEnabled)
      GpuShuffleEnv.init(rConf)

      withResource(buildFlatBatch(1024)) { input =>
        val sliced = sliceInSession(input, Array(0, 257, 700))
        val bytes = withResource(sliced) { s => serializeKudoFrames(s, flatTypes) }
        val kudoCols = deserializeToKudoColumns(bytes, flatTypes)
        withResource(kudoCols) { cols =>
          assert(cols.forall(_.spillableKudoTable.peekMagicInt() == LshfShuffle.MAGIC))
          val op = new KudoGpuTableOperator(flatTypes)
          withResource(op.concat(cols)) { decoded =>
            compareBatches(input, decoded)
          }
        }
      }
    }
  }

  test("KudoGpuTableOperator handles mixed LSHF and standard Kudo frames") {
    val conf = new SparkConf()
      .set(RapidsConf.SHUFFLE_KUDO_SERIALIZER_ENABLED.key, "true")
      .set(RapidsConf.SHUFFLE_KUDO_READ_MODE.key, "GPU")
      .set(RapidsConf.SHUFFLE_KUDO_COMPRESSION_CODEC.key, "lshf")
      .set(RapidsConf.SHUFFLE_KUDO_LSHF_MIN_ROWS.key, "500")
      .set(RapidsConf.SHUFFLE_KUDO_LSHF_MIN_BYTES.key, "0")

    TestUtils.withGpuSparkSession(conf) { _ =>
      GpuShuffleEnv.init(new RapidsConf(conf))
      withResource(buildFlatBatch(600)) { bigBatch =>
        withResource(buildFlatBatch(100)) { smallBatch =>
          val lshfSlices = sliceInSession(bigBatch, Array(0, 300))
          val kudoSlices = sliceInSession(smallBatch, Array(0, 50))
          val lshfBytes = withResource(lshfSlices) { s => serializeKudoFrames(s, flatTypes) }
          val kudoBytes = withResource(kudoSlices) { s => serializeKudoFrames(s, flatTypes) }
          val allCols = deserializeToKudoColumns(lshfBytes, flatTypes) ++
            deserializeToKudoColumns(kudoBytes, flatTypes)
          withResource(allCols) { cols =>
            val lshfCount = cols.count(_.spillableKudoTable.peekMagicInt() == LshfShuffle.MAGIC)
            assert(lshfCount == 2)
            assert(cols.length == 4)
            val op = new KudoGpuTableOperator(flatTypes)
            withResource(op.concat(cols)) { decoded =>
              assertResult(700)(decoded.numRows())
            }
          }
        }
      }
    }
  }

  test("CPU Kudo read mode disables LSHF config and KudoTableOperator rejects LSHF frames") {
    val cpuReadConf = new SQLConf()
    cpuReadConf.setConfString(RapidsConf.SHUFFLE_KUDO_SERIALIZER_ENABLED.key, "true")
    cpuReadConf.setConfString(RapidsConf.SHUFFLE_KUDO_READ_MODE.key, "CPU")
    cpuReadConf.setConfString(RapidsConf.SHUFFLE_KUDO_COMPRESSION_CODEC.key, "lshf")
    val rConf = new RapidsConf(cpuReadConf)
    assert(!rConf.shuffleKudoLshfEnabled)

    val conf = new SparkConf()
      .set(RapidsConf.SHUFFLE_KUDO_COMPRESSION_CODEC.key, "lshf")
      .set(RapidsConf.SHUFFLE_KUDO_LSHF_MIN_ROWS.key, "0")
      .set(RapidsConf.SHUFFLE_KUDO_LSHF_MIN_BYTES.key, "0")
    TestUtils.withGpuSparkSession(conf) { _ =>
      GpuShuffleEnv.init(new RapidsConf(conf))
      withResource(buildFlatBatch(64)) { input =>
        val sliced = sliceInSession(input, Array(0))
        val bytes = withResource(sliced) { s => serializeKudoFrames(s, flatTypes) }
        val kudoCols = deserializeToKudoColumns(bytes, flatTypes)
        withResource(kudoCols) { cols =>
          val cpuOp = new KudoTableOperator(
            Some(new KudoSerializer(GpuColumnVector.from(flatTypes))))
          val ex = intercept[IllegalStateException] {
            cpuOp.concat(cols)
          }
          assert(ex.getMessage.contains("LSHF"))
        }
      }
    }
  }

  test("nested column table falls back cleanly to standard Kudo") {
    val conf = new SparkConf()
      .set(RapidsConf.SHUFFLE_KUDO_COMPRESSION_CODEC.key, "lshf")
      .set(RapidsConf.SHUFFLE_KUDO_LSHF_MIN_ROWS.key, "0")
      .set(RapidsConf.SHUFFLE_KUDO_LSHF_MIN_BYTES.key, "0")
    val nestedTypes: Array[DataType] = Array(IntegerType, ArrayType(IntegerType))

    TestUtils.withGpuSparkSession(conf) { _ =>
      GpuShuffleEnv.init(new RapidsConf(conf))
      withResource(ColumnVector.fromInts(1, 2, 3, 4)) { ints =>
        val listType = new ai.rapids.cudf.HostColumnVector.ListType(
          true, new ai.rapids.cudf.HostColumnVector.BasicType(true, DType.INT32))
        withResource(ColumnVector.fromLists(
            listType,
            java.util.Arrays.asList(1, 2),
            java.util.Arrays.asList(3),
            java.util.Arrays.asList(),
            java.util.Arrays.asList(4, 5))) { lists =>
          withResource(new Table(ints, lists)) { tbl =>
            withResource(GpuColumnVector.from(tbl, nestedTypes)) { input =>
              val sliced = sliceInSession(input, Array(0, 2))
              val bytes = withResource(sliced) { s => serializeKudoFrames(s, nestedTypes) }
              val kudoCols = deserializeToKudoColumns(bytes, nestedTypes)
              withResource(kudoCols) { cols =>
                assert(cols.forall(_.spillableKudoTable.peekMagicInt() != LshfShuffle.MAGIC))
                val op = new KudoGpuTableOperator(nestedTypes)
                withResource(op.concat(cols)) { decoded =>
                  assertResult(4)(decoded.numRows())
                }
              }
            }
          }
        }
      }
    }
  }

  test("UCX LSHF codec compresses without contiguousSplit and decodes via GpuCoalesceBatches") {
    val conf = new SparkConf()
      .set(RapidsConf.SHUFFLE_COMPRESSION_CODEC.key, "lshf")
    TestUtils.withGpuSparkSession(conf) { _ =>
      val rConf = new RapidsConf(conf)
      GpuShuffleEnv.init(rConf)
      assert(GpuShuffleEnv.isLshfShuffleCodec)
      assert(GpuShuffleEnv.rapidsShuffleCodec.isEmpty)

      withResource(buildFlatBatch(1024)) { input =>
        val gp = new GpuPartitioning {
          override val numPartitions: Int = 3
          override def usesGPUShuffle: Boolean = true
          override def usesKudoGPUSlicing: Boolean = false
        }
        GpuColumnVector.incRefCounts(input)
        val cols = GpuColumnVector.extractColumns(input)
        val compressedBatches = gp.sliceInternalOnGpuAndClose(
          input.numRows(), Array(0, 300, 700), cols)
        closeOnExcept(compressedBatches) { batches =>
          assertResult(3)(batches.length)
          batches.foreach { cb =>
            assert(GpuCompressedColumnVector.isBatchCompressed(cb))
            val cv = cb.column(0).asInstanceOf[GpuCompressedColumnVector]
            assert(MetaUtils.isLshfCompressed(cv))
          }
        }
        val iter = new GpuCompressionAwareCoalesceIterator(
          compressedBatches.iterator,
          flatTypes,
          TargetSize(64L * 1024 * 1024),
          64L * 1024 * 1024,
          NoopMetric, NoopMetric, NoopMetric, NoopMetric, NoopMetric,
          NoopMetric, NoopMetric, "LshfTest",
          TableCompressionCodec.makeCodecConfig(rConf))
        assert(iter.hasNext)
        withResource(iter.next()) { decoded =>
          compareBatches(input, decoded)
        }
        assert(!iter.hasNext)
      }
    }
  }
}

class GpuLshfShuffleRetrySuite extends RmmSparkRetrySuiteBase {
  test("kudo LSHF serializer retries on GPU OOM") {
    val sqlConf = new SQLConf()
    sqlConf.setConfString(RapidsConf.SHUFFLE_COMPRESSION_CODEC.key, "none")
    sqlConf.setConfString(RapidsConf.SHUFFLE_KUDO_SERIALIZER_ENABLED.key, "true")
    sqlConf.setConfString(RapidsConf.SHUFFLE_KUDO_READ_MODE.key, "GPU")
    sqlConf.setConfString(RapidsConf.SHUFFLE_KUDO_COMPRESSION_CODEC.key, "lshf")
    sqlConf.setConfString(RapidsConf.SHUFFLE_KUDO_LSHF_MIN_ROWS.key, "0")
    sqlConf.setConfString(RapidsConf.SHUFFLE_KUDO_LSHF_MIN_BYTES.key, "0")

    SQLConf.withExistingConf(sqlConf) {
      val gp = new GpuPartitioning {
        override val numPartitions: Int = 3
      }
      withResource(new Table.TestBuilder()
        .column(9, null.asInstanceOf[java.lang.Integer], 8, 7, 6, 5, 4, 3, 2, 1)
        .column("nine", "eight", null, null, "six", "five", "four", "three", "two", "one")
        .build()) { tbl =>
        withResource(GpuColumnVector.from(tbl, Array[DataType](IntegerType, StringType))) { batch =>
          GpuColumnVector.incRefCounts(batch)
          val cols = GpuColumnVector.extractColumns(batch)
          RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
            RmmSpark.OomInjectionType.GPU.ordinal, 0)
          withResource(gp.sliceInternalGpuOrCpuAndClose(
              batch.numRows(), Array(0, 3, 7), cols).map(_._1)) { res =>
            assertResult(3)(res.length)
            val retryCount = RmmSpark.getAndResetNumRetryThrow(1)
            assert(retryCount > 0, s"expected at least one retry but saw $retryCount")
          }
        }
      }
    }
  }
}
