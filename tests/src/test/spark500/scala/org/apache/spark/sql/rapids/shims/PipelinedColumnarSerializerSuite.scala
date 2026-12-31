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
{"spark":["500"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.shims

import java.util.concurrent.{CountDownLatch, TimeUnit}

import ai.rapids.cudf.{HostColumnVector, HostMemoryBuffer, Table}
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.CudfTestHelper.withRecordedHostAllocations
import com.nvidia.spark.rapids.RapidsConf.ShuffleKudoMode
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.jni.RmmSpark
import com.nvidia.spark.rapids.shims.GpuHashPartitioning
import org.scalatest.concurrent.{Signaler, ThreadSignaler, TimeLimits}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.time.{Seconds, Span}

import org.apache.spark._
import org.apache.spark.rdd.RDD
import org.apache.spark.shuffle.local.pipelined.PipelinedChannelShuffleManager
import org.apache.spark.shuffle.streaming.StreamingShuffleManager
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.{AttributeReference, ExprId}
import org.apache.spark.sql.execution.CoalescedPartitionSpec
import org.apache.spark.sql.execution.exchange.ShuffleExchangeExec
import org.apache.spark.sql.execution.metric._
import org.apache.spark.sql.rapids.GpuShuffleDependency
import org.apache.spark.sql.rapids.execution._
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch

object PipelinedColumnarSerializerSuite {
  val schema: Array[DataType] = Array(IntegerType, StringType, LongType)
  @volatile var mapLatch: CountDownLatch = _
  def buildBatch(s: Int): ColumnarBatch = withResource(new Table.TestBuilder()
    .column(Integer.valueOf(s), null, Integer.valueOf(s + 1), Integer.valueOf(s + 2))
    .column(s"k-$s", null, "utf8-\u00e9", "").column(java.lang.Long.valueOf(s * 100L),
      java.lang.Long.valueOf(1L), null, java.lang.Long.valueOf(-s.toLong)).build())(
    GpuColumnVector.from(_, schema))
  def decode(cb: ColumnarBatch): Seq[(Option[Int], Option[String], Option[Long])] =
    withResource(GpuColumnVector.extractBases(cb).safeMap(_.copyToHost())) { c =>
      val i = c(0).asInstanceOf[HostColumnVector]
      val s = c(1).asInstanceOf[HostColumnVector]
      val l = c(2).asInstanceOf[HostColumnVector]
      (0 until cb.numRows()).map(r => (Option.unless(i.isNull(r))(i.getInt(r)),
        Option.unless(s.isNull(r))(s.getJavaString(r)), Option.unless(l.isNull(r))(l.getLong(r))))
    }
  def coalesce(it: Iterator[ColumnarBatch], dt: Array[DataType],
      kudo: Boolean, mode: ShuffleKudoMode.Value): Iterator[ColumnarBatch] =
    GpuShuffleCoalesceUtils.getGpuShuffleCoalesceIterator(it, Long.MaxValue, dt,
      CoalesceReadOption(kudo, mode, useAsync = false), Map.empty.withDefaultValue(NoopMetric))
  def countRows(kudo: Boolean, mode: ShuffleKudoMode.Value)(
      tc: TaskContext, it: Iterator[ColumnarBatch]): Int =
    if (tc == null) -1 else coalesce(it, schema, kudo, mode).map(withResource(_)(_.numRows())).sum
}

class PipelinedColumnarSerializerSuite extends AnyFunSuite with TimeLimits {
  import PipelinedColumnarSerializerSuite._
  private implicit val signaler: Signaler = ThreadSignaler
  private val channelMgr = classOf[PipelinedChannelShuffleManager].getName
  private val streamingMgr = classOf[StreamingShuffleManager].getName

  private def withSpark(mgr: String, useKudo: Boolean = true,
      mode: ShuffleKudoMode.Value = ShuffleKudoMode.GPU)(f: SparkSession => Unit): Unit = {
    assume(!sys.env.get("CUDA_VISIBLE_DEVICES").contains(""), "requires a visible GPU")
    TrampolineUtil.cleanupAnyExistingSession()
    val conf = new SparkConf().setAll(Seq("spark.plugins" -> "com.nvidia.spark.SQLPlugin",
      "spark.ui.enabled" -> "false", RapidsConf.ALLOW_MULTIPLE_JARS.key -> "ALWAYS",
      RapidsConf.CONCURRENT_GPU_TASKS.key -> "2", RapidsConf.RMM_ALLOC_FRACTION.key -> "0.10",
      "spark.cudf.memory.gpu.minAllocFraction" -> "0.01",
      "spark.cudf.memory.gpu.maxAllocFraction" -> "0.20",
      "spark.shuffle.manager.incremental" -> mgr,
      "spark.shuffle.pipelined.channel.batchSize" -> "4",
      "spark.shuffle.streaming.writerConnectionTimeout" -> "15s",
      RapidsConf.SHUFFLE_COMPRESSION_CODEC.key -> "none",
      RapidsConf.SHUFFLE_ASYNC_READ_ENABLED.key -> "false",
      RapidsConf.SHUFFLE_KUDO_SERIALIZER_ENABLED.key -> useKudo.toString,
      RapidsConf.SHUFFLE_KUDO_WRITE_MODE.key -> mode.toString,
      RapidsConf.SHUFFLE_KUDO_READ_MODE.key -> mode.toString))
    val s = SparkSession.builder().master("local[8]").appName("Channel").config(conf).getOrCreate()
    try f(s) finally s.stop()
  }

  private def slice(cb: ColumnarBatch, splits: Array[Int]): Array[(ColumnarBatch, Int)] = {
    val gp = new GpuPartitioning { override val numPartitions: Int = splits.length }
    GpuColumnVector.incRefCounts(cb)
    gp.sliceInternalGpuOrCpuAndClose(cb.numRows(), splits, GpuColumnVector.extractColumns(cb))
  }

  private def buildRdd(sc: SparkContext, in: RDD[ColumnarBatch], useKudo: Boolean,
      mode: ShuffleKudoMode.Value, sm: Map[String, GpuMetric]): ShuffledBatchRDD = {
    val attrs = schema.indices.map(i => AttributeReference(s"c$i", schema(i))(exprId = ExprId(i)))
    val part = GpuHashPartitioning(Seq(GpuBoundReference(0, IntegerType, true)(ExprId(0), "c0")), 2)
    val ser = new GpuColumnarBatchSerializer(sm, schema, mode, useKudo, true)
    val wm = SQLShuffleWriteMetricsReporter.createShuffleWriteMetrics(sc)
    val proc = ShuffleExchangeExec.createShuffleWriteProcessor(wm)
    val dep = GpuShuffleExchangeExecBase.prepareBatchShuffleDependency(in, attrs, part, schema,
      ser, false, false, false, sm, wm, Map.empty, None, Seq.empty, false, None,
      Some((r, p) => new PipelinedShuffleDependency(r, p, ser, shuffleWriterProcessor = proc)))
    val rm = SQLShuffleReadMetricsReporter.createShuffleReadMetrics(sc) ++
      Seq(GpuMetric.NUM_PARTITIONS, GpuMetric.PARTITION_SIZE).map(n =>
        n -> SQLMetrics.createMetric(sc, n))
    new ShuffledBatchRDD(dep, rm, Array(CoalescedPartitionSpec(0, 1), CoalescedPartitionSpec(1, 2)))
  }

  test("requiresDetachedRecords is true only for PipelinedShuffleDependency on channel manager") {
    var saved: PipelinedShuffleDependency[Int, ColumnarBatch, ColumnarBatch] = null
    withSpark(channelMgr) { spark =>
      val empty = spark.sparkContext.emptyRDD[(Int, ColumnarBatch)]
      saved = new PipelinedShuffleDependency(empty, new HashPartitioner(2))
      assert(PipelinedShuffleShims.requiresDetachedRecords(saved))
      val blocking = new GpuShuffleDependency(empty, new HashPartitioner(2), Array.empty,
        useGPUShuffle = false, useMultiThreadedShuffle = false)
      assert(!PipelinedShuffleShims.requiresDetachedRecords(blocking))
    }
    assert(SparkEnv.get == null)
    assert(!PipelinedShuffleShims.requiresDetachedRecords(saved))
    withSpark(streamingMgr)(s => assert(!PipelinedShuffleShims.requiresDetachedRecords(
      new PipelinedShuffleDependency(s.sparkContext.emptyRDD[(Int, ColumnarBatch)],
        new HashPartitioner(2)))))
  }

  test("live channel detaches slices, prunes dead reducers, and handles >300-col & 0-col") {
    val detach = GpuColumnarBatchSerializer.detachBatchForChannel _
    val key = (r: (Option[Int], Option[String], Option[Long])) =>
      (r._1.getOrElse(Int.MinValue), r._2.getOrElse(""), r._3.getOrElse(0L))
    Seq((true, ShuffleKudoMode.GPU), (true, ShuffleKudoMode.CPU), (false, ShuffleKudoMode.CPU))
      .foreach { cfg =>
        val useKudo = cfg._1
        val mode = cfg._2
        withSpark(channelMgr, useKudo, mode) { spark =>
          withRecordedHostAllocations { recorder =>
            val sc = spark.sparkContext
            val expected = (0 until 2).flatMap(m => (0 until 8).flatMap(b =>
              withResource(buildBatch(m * 100 + b))(decode))).sortBy(key)
            mapLatch = new CountDownLatch(2)
            def makeIn: RDD[ColumnarBatch] = sc.parallelize(0 until 2, 2).mapPartitionsWithIndex {
              (m, _) =>
                TaskContext.get().addTaskCompletionListener[Unit](_ => mapLatch.countDown())
                (0 until 8).iterator.map(b => buildBatch(m * 100 + b))
            }
            val dataSize = GpuMetric.wrap(SQLMetrics.createSizeMetric(sc, "dataSize"))
            val sm = Map[String, GpuMetric](
              GpuShuffleExchangeExecBase.METRIC_DATA_SIZE -> dataSize).withDefaultValue(NoopMetric)
            def newInst(dt: Array[DataType], kudo: Boolean = useKudo) =
              new GpuColumnarBatchSerializer(sm, dt, mode, kudo, false).newInstance()
            val rows = failAfter(Span(60, Seconds))(buildRdd(sc, makeIn, useKudo, mode, sm)
              .mapPartitions { raw =>
                assert(mapLatch.await(30, TimeUnit.SECONDS))
                coalesce(raw, schema, useKudo, mode)
                  .flatMap(withResource(_)(decode)).toList.iterator
              }.collect()).sortBy(key)
            assertResult(expected)(rows.toSeq)
            assert(dataSize.value > 0L)
            val sub = failAfter(Span(60, Seconds))(sc.runJob(
              buildRdd(sc, makeIn, useKudo, mode, sm), countRows(useKudo, mode) _, Seq(0)).sum)
            assert(sub > 0)
            assert(sub < expected.size)
            RmmSpark.currentThreadIsDedicatedToTask(1L)
            try {
              withResource(buildBatch(7)) { b =>
                val inst = newInst(schema)
                val exp = decode(b)
                val det = withResource(slice(b, Array(0, 2)).map(_._1)) { parts =>
                  parts.safeMap { sl =>
                    RmmSpark.forceRetryOOM(
                      RmmSpark.getCurrentThreadId, 1, RmmSpark.OomInjectionType.CPU.ordinal, 0)
                    detach(sl, inst)
                  }
                }
                closeOnExcept(det)(_ => assert(RmmSpark.getAndResetNumRetryThrow(1) > 0))
                withResource(coalesce(det.iterator, schema, useKudo, mode).toSeq) { out =>
                  assertResult(exp)(out.flatMap(decode))
                }
              }
              val rOnly = detach(new ColumnarBatch(Array.empty, 19), newInst(Array.empty))
              withResource(coalesce(Iterator.single(rOnly), Array.empty, useKudo, mode).toSeq) {
                o => assertResult(19)(o.map(_.numRows()).sum)
              }
              if (useKudo && mode == ShuffleKudoMode.GPU) {
                val wt = Array.fill[DataType](320)(IntegerType)
                val tb = new Table.TestBuilder()
                (0 until 320).foreach(c => tb.column(Integer.valueOf(c), null, Integer.valueOf(1)))
                val wi = newInst(wt, kudo = true)
                val wo = withResource(withResource(tb.build())(GpuColumnVector.from(_, wt))) { wb =>
                  withResource(slice(wb, Array(0, 1)).map(_._1)) { parts =>
                    parts.safeMap { sl =>
                      val raw = sl.column(0).asInstanceOf[SlicedSerializedColumnVector].getWrap
                      withResource(new ColumnarBatch(Array(
                          new SlicedSerializedColumnVector(raw, 0, raw.getLength.toInt - 1)), 1))(
                        t => intercept[IllegalArgumentException](detach(t, wi)))
                      detach(sl, wi)
                    }
                  }
                }
                withResource(coalesce(wo.iterator, wt, true, mode).toSeq) { out =>
                  assertResult(3)(out.map(_.numRows()).sum)
                  assertResult(320)(out.head.numCols())
                }
                withResource(HostMemoryBuffer.allocate(8, false)) { bad =>
                  bad.setLong(0, 0L)
                  withResource(new ColumnarBatch(
                      Array(new SlicedSerializedColumnVector(bad, 0, 8)), 1))(c =>
                    intercept[IllegalStateException](detach(c, wi)))
                }
              }
            } finally RmmSpark.removeAllCurrentThreadAssociation()
            assert(recorder.allClosed)
          }
        }
      }
  }
}
