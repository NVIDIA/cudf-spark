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

import scala.collection.mutable.ArrayBuffer

import _root_.io.netty.buffer.{ByteBufInputStream, ByteBufOutputStream, Unpooled}
import ai.rapids.cudf.Table
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.CudfTestHelper.withRecordedHostAllocations
import com.nvidia.spark.rapids.RapidsConf.ShuffleKudoMode
import com.nvidia.spark.rapids.RapidsPluginImplicits._

import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.execution.GpuShuffleExchangeExecBase.{METRIC_DATA_SIZE, METRIC_SHUFFLE_DESER_STREAM_TIME, METRIC_SHUFFLE_SER_COPY_BUFFER_TIME, METRIC_SHUFFLE_SER_STREAM_TIME, METRIC_SHUFFLE_STALLED_BY_INPUT_STREAM}
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.types.{DataType, IntegerType, LongType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuColumnarBatchSerializerSuite extends RmmSparkRetrySuiteBase {
  private val schema: Array[DataType] = Array(IntegerType, StringType, LongType)
  private val allModes = Seq(
    (true, ShuffleKudoMode.GPU), (true, ShuffleKudoMode.CPU), (false, ShuffleKudoMode.CPU))

  private def newMetrics(): Map[String, GpuMetric] = Seq(METRIC_DATA_SIZE,
    METRIC_SHUFFLE_SER_STREAM_TIME, METRIC_SHUFFLE_SER_COPY_BUFFER_TIME,
    METRIC_SHUFFLE_DESER_STREAM_TIME, METRIC_SHUFFLE_STALLED_BY_INPUT_STREAM
  ).map(_ -> new LocalGpuMetric()).toMap.withDefaultValue(NoopMetric)

  private def buildBatch(s: Int): ColumnarBatch = withResource(new Table.TestBuilder()
    .column(Integer.valueOf(s), null.asInstanceOf[Integer], Integer.valueOf(s + 2))
    .column(s"row-$s", null, s"utf8-\u00e9-$s").column(java.lang.Long.valueOf(s * 10L),
      null.asInstanceOf[java.lang.Long], java.lang.Long.valueOf(-s.toLong)).build())(
    t => GpuColumnVector.from(t, schema))

  private def extractRows(cb: ColumnarBatch): Seq[(Option[Int], Option[String], Option[Long])] =
    withResource(GpuColumnVector.extractBases(cb).safeMap(_.copyToHost())) { c =>
      (0 until cb.numRows()).map(r => (if (c(0).isNull(r)) None else Some(c(0).getInt(r)),
        if (c(1).isNull(r)) None else Some(c(1).getJavaString(r)),
        if (c(2).isNull(r)) None else Some(c(2).getLong(r))))
    }

  private def partitionBatch(
      cb: ColumnarBatch, useKudo: Boolean, mode: ShuffleKudoMode.Value): Seq[ColumnarBatch] = {
    val conf = new SQLConf()
    Seq(RapidsConf.SHUFFLE_COMPRESSION_CODEC.key -> "none",
      RapidsConf.SHUFFLE_KUDO_SERIALIZER_ENABLED.key -> useKudo.toString,
      RapidsConf.SHUFFLE_KUDO_WRITE_MODE.key -> mode.toString
    ).foreach { case (k, v) => conf.setConfString(k, v) }
    SQLConf.withExistingConf(conf) {
      GpuColumnVector.incRefCounts(cb)
      (new GpuPartitioning { override val numPartitions = 1 }).sliceInternalGpuOrCpuAndClose(
        cb.numRows(), Array(0), GpuColumnVector.extractColumns(cb)).map(_._1).toSeq
    }
  }

  private def withTaskContext[T](id: Long = 1L)(body: MockTaskContext => T): T = {
    val tc = new MockTaskContext(id, 0); TrampolineUtil.setTaskContext(tc)
    try body(tc) finally try tc.markTaskComplete() finally {
      TrampolineUtil.unsetTaskContext(); ScalableTaskCompletion.reset()
    }
  }

  test("ByteBuf stream parity, single listener, and shared Kudo buffer reuse across 240 frames") {
    withRecordedHostAllocations { recorder =>
      allModes.foreach { case (useKudo, kudoMode) =>
        val (bbMetrics, refMetrics) = (newMetrics(), newMetrics())
        val bbSer = new GpuColumnarBatchSerializer(bbMetrics, schema, kudoMode, useKudo, true)
        val refSer = new GpuColumnarBatchSerializer(refMetrics, schema, kudoMode, useKudo, true)
        val expected = new ArrayBuffer[(Option[Int], Option[String], Option[Long])]()
        val (deser, addrs) = (new ArrayBuffer[ColumnarBatch](), new ArrayBuffer[(Long, Long)]())
        try {
          withTaskContext() { _ =>
            val (wInst, rInst) = (bbSer.newInstance(), bbSer.newInstance())
            val (refW, refR) = (refSer.newInstance(), refSer.newInstance())
            (0 until 240).foreach { idx =>
              withResource(buildBatch(idx)) { input =>
                expected ++= extractRows(input)
                withResource(partitionBatch(input, useKudo, kudoMode)) { slices =>
                  val (directBuf, baos) = (Unpooled.directBuffer(16), new ByteArrayOutputStream())
                  try {
                    withResource(wInst.serializeStream(new ByteBufOutputStream(directBuf)))(
                      _.writeValue(slices.head))
                    withResource(refW.serializeStream(baos))(_.writeValue(slices.head))
                    val (refBytes, frameBytes) = (baos.toByteArray,
                      new Array[Byte](directBuf.readableBytes()))
                    directBuf.getBytes(directBuf.readerIndex(), frameBytes)
                    assert(frameBytes.sameElements(refBytes))
                    rInst.deserializeStream(new ByteBufInputStream(directBuf)).asKeyValueIterator
                      .foreach { kv =>
                        val cb = kv._2.asInstanceOf[ColumnarBatch]
                        if (cb.column(0).isInstanceOf[KudoSerializedTableColumn]) {
                          withResource(cb.column(0).asInstanceOf[KudoSerializedTableColumn]
                            .spillableKudoTable.makeKudoTable)(kt => Option(kt.getBuffer)
                            .foreach(b => addrs += ((b.getAddress, b.getLength))))
                        }
                        deser += cb
                      }
                    withResource(refR.deserializeStream(new ByteArrayInputStream(refBytes)))(
                      _.asKeyValueIterator.foreach(kv =>
                        withResource(kv._2.asInstanceOf[ColumnarBatch])(_ => ())))
                  } finally directBuf.release()
                }
              }
            }
            val (regs, allocs) = rInst match {
              case g: KudoGpuSerializerInstance => (g.byteBufTracker.taskCompletionRegistrations,
                g.sharedState.sharedAllocations)
              case c: KudoSerializerInstance => (c.byteBufTracker.taskCompletionRegistrations,
                c.sharedState.sharedAllocations)
              case j: GpuColumnarBatchSerializerInstance =>
                (j.byteBufTracker.taskCompletionRegistrations, 0)
            }
            assert(regs == 1 && bbMetrics(METRIC_DATA_SIZE).value > 0L &&
              bbMetrics(METRIC_DATA_SIZE).value == refMetrics(METRIC_DATA_SIZE).value &&
              bbMetrics(METRIC_SHUFFLE_SER_STREAM_TIME).value > 0L &&
              bbMetrics(METRIC_SHUFFLE_DESER_STREAM_TIME).value > 0L && (!useKudo ||
              (allocs >= 1 && allocs < 10 && addrs(6)._1 == addrs(5)._1 + addrs(5)._2)))
          }
          val opt = CoalesceReadOption(kudoEnabled = useKudo, kudoMode = kudoMode, useAsync = false)
          val gpuOut = GpuShuffleCoalesceUtils.getGpuShuffleCoalesceIterator(
            deser.iterator, Long.MaxValue, schema, opt, newMetrics()).toSeq; deser.clear()
          withResource(gpuOut)(batches => assert(batches.flatMap(extractRows) == expected))
        } finally deser.safeClose()
      }
      assert(recorder.allClosed)
    }
  }

  test("ByteBufInputStream skips BufferedInputStream read-ahead, 0-col, and task-end cleanup") {
    withRecordedHostAllocations { recorder =>
      allModes.foreach { case (useKudo, mode) =>
        val ser = new GpuColumnarBatchSerializer(newMetrics(), Array.empty, mode, useKudo, false)
        withTaskContext() { _ =>
          val (inst, buf) = (ser.newInstance(), Unpooled.buffer(32))
          try withResource(inst.serializeStream(new ByteBufOutputStream(buf))) { out =>
            out.writeValue(new ColumnarBatch(Array.empty, 7))
            val firstLen = buf.readableBytes(); out.writeValue(new ColumnarBatch(Array.empty, 13))
            val (bbIn, secondLen) = (new ByteBufInputStream(buf), buf.readableBytes() - firstLen)
            val iter = inst.deserializeStream(bbIn).asKeyValueIterator
            withResource(iter.next()._2.asInstanceOf[ColumnarBatch])(
              b0 => assert(b0.numRows() == 7 && bbIn.available() == secondLen))
            withResource(iter.next()._2.asInstanceOf[ColumnarBatch])(
              b1 => assert(b1.numRows() == 13 && !iter.hasNext))
          } finally buf.release()
        }
      }
      val gMode = ShuffleKudoMode.GPU
      val ser = new GpuColumnarBatchSerializer(newMetrics(), schema, gMode, true, false)
      val (rInst, wInst, retained) = (ser.newInstance().asInstanceOf[KudoGpuSerializerInstance],
        ser.newInstance(), Unpooled.directBuffer(64))
      withTaskContext(99L) { _ =>
        withResource(buildBatch(1))(in => withResource(partitionBatch(in, true, gMode)) { sl =>
          (0 until 6).foreach { _ =>
            val f = Unpooled.directBuffer(64)
            try {
              withResource(wInst.serializeStream(new ByteBufOutputStream(f)))(_.writeValue(sl.head))
              rInst.deserializeStream(new ByteBufInputStream(f)).asKeyValueIterator
                .foreach(kv => withResource(kv._2.asInstanceOf[ColumnarBatch])(_ => ()))
            } finally f.release()
          }
          withResource(wInst.serializeStream(new ByteBufOutputStream(retained))) { s =>
            s.writeValue(sl.head); s.writeValue(sl.head)
          }
          withResource(rInst.deserializeStream(new ByteBufInputStream(retained, true))
            .asKeyValueIterator.next()._2.asInstanceOf[ColumnarBatch])(_ => ())
          assert(rInst.sharedState.sharedBuffer.isDefined && retained.refCnt() == 1 &&
            rInst.byteBufTracker.taskCompletionRegistrations == 1)
        })
      }
      assert(retained.refCnt() == 0 && rInst.sharedState.sharedBuffer.isEmpty && recorder.allClosed)
    }
  }
}
