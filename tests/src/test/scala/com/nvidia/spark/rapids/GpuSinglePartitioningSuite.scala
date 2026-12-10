/*
 * Copyright (c) 2020-2026, NVIDIA CORPORATION.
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

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, ObjectInputStream, ObjectOutputStream}
import java.math.RoundingMode

import ai.rapids.cudf.Table
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsConf.ShuffleKudoMode
import com.nvidia.spark.rapids.shims.SparkShimImpl
import org.scalatest.concurrent.{Signaler, ThreadSignaler, TimeLimits}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.time.{Seconds, Span}

import org.apache.spark.SparkConf
import org.apache.spark.sql.catalyst.plans.physical.SinglePartition
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.GpuShuffleEnv
import org.apache.spark.sql.rapids.execution.GpuShuffleExchangeExecBase
import org.apache.spark.sql.types.{DecimalType, DoubleType, IntegerType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuSinglePartitioningSuite extends AnyFunSuite with TimeLimits {
  private def buildBatch(): ColumnarBatch = {
    withResource(new Table.TestBuilder()
        .column(5, null.asInstanceOf[java.lang.Integer], 3, 1, 1, 1, 1, 1, 1, 1)
        .column("five", "two", null, null, "one", "one", "one", "one", "one", "one")
        .column(5.0, 2.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        .decimal64Column(-3, RoundingMode.UNNECESSARY ,
          5.1, null, 3.3, 4.4e2, 0, -2.1e-1, 1.111, 2.345, null, 1.23e3)
        .build()) { table =>
      GpuColumnVector.from(table, Array(IntegerType, StringType, DoubleType,
        DecimalType(ai.rapids.cudf.DType.DECIMAL64_MAX_PRECISION, 3)))
    }
  }

  test("generates contiguous split uncompressed") {
    val conf = new SparkConf()
      .set("spark.shuffle.manager", GpuShuffleEnv.RAPIDS_SHUFFLE_CLASS)
      // set up as UCX because that's what triggers nvcomp
      .set("spark.rapids.shuffle.mode", RapidsConf.RapidsShuffleManagerMode.UCX.toString)
      .set(RapidsConf.SHUFFLE_COMPRESSION_CODEC.key, "none")
    TestUtils.withGpuSparkSession(conf) { _ =>
      GpuShuffleEnv.init(new RapidsConf(conf))
      val partitioner = GpuSinglePartitioning
      withResource(buildBatch()) { batch =>
        withResource(GpuColumnVector.from(batch)) { table =>
          withResource(table.contiguousSplit()) { contigTables =>
            val expected = contigTables.head
            // partition will consume batch, so increment refcounts enabling withResource to close
            GpuColumnVector.extractBases(batch).foreach(_.incRefCount())
            val result =
              partitioner.columnarEvalAny(batch).asInstanceOf[Array[(ColumnarBatch, Int)]]
            try {
              assertResult(1)(result.length)
              assertResult(0)(result.head._2)
              val resultBatch = result.head._1
              // verify this is a contiguous split table
              assert(TestUtils.isBatchPacked(resultBatch))
              val packedColumn = resultBatch.column(0).asInstanceOf[GpuPackedTableColumn]
              val actual = packedColumn.getContiguousTable
              assertResult(expected.getBuffer.getLength)(actual.getBuffer.getLength)
              assertResult(expected.getMetadataDirectBuffer)(actual.getMetadataDirectBuffer)
              TestUtils.compareTables(expected.getTable, actual.getTable)
            } finally {
              result.foreach(_._1.close())
            }
          }
        }
      }
    }
  }

  test("GPU kudo serializer writes GPU slices and rejects CPU slices") {
    // The session asks for CPU kudo writes, so the partitioner slices by its own modes.
    TestUtils.withGpuSparkSession(new SparkConf()) { _ =>
      def writeSlice(usesKudoGPUSlicing: Boolean): Int = {
        val partitioner = GpuSinglePartitioner(usesGPUShuffle = false,
          usesMultiThreadedShuffle = true, usesKudoGPUSlicing)
        withResource(buildBatch()) { batch =>
          val serializer = new GpuColumnarBatchSerializer(
            Map[String, GpuMetric]().withDefaultValue(NoopMetric),
            GpuColumnVector.extractTypes(batch), ShuffleKudoMode.GPU, useKudo = true,
            kudoMeasureBufferCopy = false)
          // partition will consume batch, so increment refcounts enabling withResource to close
          GpuColumnVector.extractBases(batch).foreach(_.incRefCount())
          val slices = partitioner.columnarEvalAny(batch).asInstanceOf[Array[(ColumnarBatch, Int)]]
          withResource(slices.map(_._1)) { batches =>
            val out = new ByteArrayOutputStream()
            withResource(serializer.newInstance().serializeStream(out)) { stream =>
              stream.writeValue(batches.head)
            }
            out.size()
          }
        }
      }
      assert(writeSlice(usesKudoGPUSlicing = true) > 0)
      val e = intercept[IllegalStateException](writeSlice(usesKudoGPUSlicing = false))
      assert(e.getMessage.contains(classOf[SlicedGpuColumnVector].getName))
      // The GPU write mode applies only with kudo on.
      assert(!new GpuColumnarBatchSerializer(Map.empty, Array.empty, ShuffleKudoMode.GPU,
        useKudo = false, kudoMeasureBufferCopy = false).needsKudoGPUSlicing)
    }
  }

  test("single-partition partitioner keeps its batch size and debug metric through " +
      "serialization") {
    val conf = new SparkConf().set(RapidsConf.SHUFFLE_PARTITIONING_MAX_CPU_BATCH_SIZE.key, "64")
    TestUtils.withGpuSparkSession(conf) { _ =>
      val copyTime = new LocalGpuMetric
      val sent = GpuSinglePartitioner(usesGPUShuffle = false, usesMultiThreadedShuffle = true,
        usesKudoGPUSlicing = false)
      sent.setupDebugMetrics(Map(GpuMetric.COPY_TO_HOST_TIME -> copyTime))
      val bytes = new ByteArrayOutputStream()
      withResource(new ObjectOutputStream(bytes)) { out =>
        // One stream writes copyTime once, so the metric read back is the partitioner's own.
        out.writeObject((sent, copyTime))
      }
      // A map task outside a SQL execution reads only the defaults from its conf.
      SQLConf.withExistingConf(new SQLConf) {
        val (partitioner, receivedCopyTime) =
          withResource(new ObjectInputStream(new ByteArrayInputStream(bytes.toByteArray))) {
            _.readObject().asInstanceOf[(GpuSinglePartitioner, LocalGpuMetric)]
          }
        withResource(buildBatch()) { batch =>
          // partition will consume batch, so increment refcounts enabling withResource to close
          GpuColumnVector.extractBases(batch).foreach(_.incRefCount())
          val slices =
            partitioner.columnarEvalAny(batch).asInstanceOf[Array[(ColumnarBatch, Int)]]
          withResource(slices.map(_._1)) { _ =>
            // Only the 64-byte limit set on the driver splits this batch.
            assert(slices.length > 1)
          }
        }
        assert(receivedCopyTime.value > 0)
      }
    }
  }

  // An RDD action runs its map tasks outside a SQL execution, so their conf lacks the session's
  // settings. Only the partitioner that the exchange built carries the shuffle's modes there.
  Seq(
    "MULTITHREADED mode" -> Seq(
      "spark.rapids.shuffle.mode" -> RapidsConf.RapidsShuffleManagerMode.MULTITHREADED.toString),
    "MULTITHREADED mode with GPU kudo writes" -> Seq(
      "spark.rapids.shuffle.mode" -> RapidsConf.RapidsShuffleManagerMode.MULTITHREADED.toString,
      RapidsConf.SHUFFLE_KUDO_WRITE_MODE.key -> "GPU"),
    // With compression off, a dropped batch leaves a zero-byte block, which no reader fetches.
    "MULTITHREADED mode with GPU kudo writes and shuffle compression off" -> Seq(
      "spark.rapids.shuffle.mode" -> RapidsConf.RapidsShuffleManagerMode.MULTITHREADED.toString,
      RapidsConf.SHUFFLE_KUDO_WRITE_MODE.key -> "GPU",
      "spark.shuffle.compress" -> "false"),
    // Spark's own reader does not reject a block that holds no batch. The suite sets the RAPIDS
    // shuffle manager for every case, so this case names Spark's own.
    "Spark's sort shuffle with GPU kudo writes" -> Seq(
      "spark.shuffle.manager" -> "sort",
      RapidsConf.SHUFFLE_KUDO_WRITE_MODE.key -> "GPU"),
    // Local mode builds no UCX transport, and still runs the GPU shuffle's caching writer.
    "UCX mode" -> Seq(
      "spark.rapids.shuffle.mode" -> RapidsConf.RapidsShuffleManagerMode.UCX.toString)
  ).foreach { case (mode, settings) =>
    test(s"RDD actions over a single-partition exchange in $mode") {
      val conf = new SparkConf()
        .set("spark.shuffle.manager", GpuShuffleEnv.RAPIDS_SHUFFLE_CLASS)
        // With AQE on, Spark 4 runs Dataset.rdd's map stages inside a SQL execution, which hands
        // them the session's settings. AQE off keeps every action below outside one.
        .set(SQLConf.ADAPTIVE_EXECUTION_ENABLED.key, "false")
        .setAll(settings)
      TestUtils.withGpuSparkSession(conf) { spark =>
        // Every case must run on the RAPIDS shuffle manager, except one that sets
        // spark.shuffle.manager. On any other manager, spark.rapids.shuffle.mode does nothing,
        // and the UCX case would pass without testing anything.
        assertResult(!settings.exists(_._1 == "spark.shuffle.manager"))(
          GpuShuffleEnv.isRapidsShuffleAvailable(new RapidsConf(spark.sparkContext.getConf)))
        val sessionSqlConf = spark.sessionState.conf
        val sessionRapidsConf = new RapidsConf(sessionSqlConf)
        assertResult(GpuShuffleEnv.useGPUShuffle(sessionRapidsConf)) {
          GpuShuffleEnv.useGPUShuffle(sessionSqlConf)
        }
        assertResult(GpuShuffleEnv.useMultiThreadedShuffle(sessionRapidsConf)) {
          GpuShuffleEnv.useMultiThreadedShuffle(sessionSqlConf)
        }
        implicit val signaler: Signaler = ThreadSignaler
        failAfter(Span(120, Seconds)) {
          val repartitioned = spark.range(0, 1000, 1, 4).repartition(1)
          assertResult(1000L)(repartitioned.queryExecution.toRdd.count())
          val plan = repartitioned.queryExecution.executedPlan
          assert(SparkShimImpl.findOperators(plan, {
            case e: GpuShuffleExchangeExecBase => e.outputPartitioning == SinglePartition
            case _ => false
          }).nonEmpty, plan)
          assertResult(1000L)(repartitioned.rdd.count())
          val counts = spark.range(0, 1000, 1, 4).groupBy().count().rdd.map(_.getLong(0))
          assertResult(Seq(1000L))(counts.collect().toSeq)
        }
      }
    }
  }
}
