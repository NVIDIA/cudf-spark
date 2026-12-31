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

import _root_.io.netty.buffer._
import ai.rapids.cudf.Table
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.CudfTestHelper.withRecordedHostAllocations
import com.nvidia.spark.rapids.RapidsConf.ShuffleKudoMode
import com.nvidia.spark.rapids.RapidsPluginImplicits._

import org.apache.spark.serializer.SerializerInstance
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.execution.GpuShuffleExchangeExecBase._
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.types.{DataType, IntegerType, LongType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuColumnarBatchSerializerSuite extends RmmSparkRetrySuiteBase {
  private val schema: Array[DataType] = Array(IntegerType, StringType, LongType)
  private val numFrames: Int = 240
  private val sampleCount: Int = KudoSerializedBatchIterator.SHARED_SAMPLE_COUNT
  private val allModes = Seq(
    (true, ShuffleKudoMode.GPU), (true, ShuffleKudoMode.CPU), (false, ShuffleKudoMode.CPU))

  private class CountingByteBufInputStream(buf: ByteBuf, release: Boolean = false)
    extends ByteBufInputStream(buf, release) {
    var closeCount: Int = 0
    override def close(): Unit = try closeCount += 1 finally super.close()
  }

  private def newMetrics(): Map[String, GpuMetric] = Seq(METRIC_DATA_SIZE,
    METRIC_SHUFFLE_SER_STREAM_TIME, METRIC_SHUFFLE_SER_COPY_BUFFER_TIME,
    METRIC_SHUFFLE_DESER_STREAM_TIME, METRIC_SHUFFLE_STALLED_BY_INPUT_STREAM
  ).map(_ -> new LocalGpuMetric()).toMap.withDefaultValue(NoopMetric)
  private def newInst(m: Map[String, GpuMetric] = newMetrics(), dt: Array[DataType] = schema,
      useKudo: Boolean = true, mode: ShuffleKudoMode.Value = ShuffleKudoMode.GPU) =
    new GpuColumnarBatchSerializer(m, dt, mode, useKudo, true).newInstance()
  private def consumeBatchRows(it: Iterator[(Any, Any)]): Int =
    withResource(it.next()._2.asInstanceOf[ColumnarBatch])(_.numRows())
  private def kudoSpan(cb: ColumnarBatch): Option[(Long, Long)] =
    Option(cb.column(0)).collect { case k: KudoSerializedTableColumn =>
      withResource(k.spillableKudoTable.makeKudoTable)(
        kt => (kt.getBuffer.getAddress, kt.getBuffer.getLength))
    }
  private def extractRows(cb: ColumnarBatch): Seq[(Option[Int], Option[String], Option[Long])] =
    withResource(GpuColumnVector.extractBases(cb).safeMap(_.copyToHost())) { cols =>
      (0 until cb.numRows()).map(r => (if (cols(0).isNull(r)) None else Some(cols(0).getInt(r)),
        if (cols(1).isNull(r)) None else Some(cols(1).getJavaString(r)),
        if (cols(2).isNull(r)) None else Some(cols(2).getLong(r))))
    }

  private def withPartitionSlice[T](seed: Int, useKudo: Boolean, mode: ShuffleKudoMode.Value)(
      body: (ColumnarBatch, ColumnarBatch) => T): T = {
    val conf = new SQLConf()
    conf.setConfString(RapidsConf.SHUFFLE_COMPRESSION_CODEC.key, "none")
    conf.setConfString(RapidsConf.SHUFFLE_KUDO_SERIALIZER_ENABLED.key, useKudo.toString)
    conf.setConfString(RapidsConf.SHUFFLE_KUDO_WRITE_MODE.key, mode.toString)
    val batch = withResource(new Table.TestBuilder()
      .column(Integer.valueOf(seed), null.asInstanceOf[Integer], Integer.valueOf(seed + 2))
      .column(s"row-$seed", null, s"utf8-\u00e9-$seed").column(java.lang.Long.valueOf(seed * 10L),
        null.asInstanceOf[java.lang.Long], java.lang.Long.valueOf(-seed.toLong)).build())(
      GpuColumnVector.from(_, schema))
    withResource(batch) { input =>
      val slices = SQLConf.withExistingConf(conf) {
        GpuColumnVector.incRefCounts(input)
        (new GpuPartitioning { override val numPartitions: Int = 1 }).sliceInternalGpuOrCpuAndClose(
          input.numRows(), Array(0), GpuColumnVector.extractColumns(input)).map(_._1).toSeq
      }
      withResource(slices)(s => body(input, s.head))
    }
  }

  private def makeFrameBuf(w: SerializerInstance, s: ColumnarBatch, repeats: Int = 1): ByteBuf = {
    val buf = Unpooled.directBuffer(64)
    withResource(w.serializeStream(new ByteBufOutputStream(buf)))(
      out => (0 until repeats).foreach(_ => out.writeValue(s)))
    buf
  }

  private def withTaskContext[T](id: Long = 1L)(body: MockTaskContext => T): T = {
    val tc = new MockTaskContext(id, 0)
    TrampolineUtil.setTaskContext(tc)
    try body(tc) finally Seq[AutoCloseable](() => tc.markTaskComplete(),
      () => TrampolineUtil.unsetTaskContext(), () => ScalableTaskCompletion.reset()).safeClose()
  }

  test("ByteBuf stream parity, callback removal, and shared Kudo buffer reuse across frames") {
    withRecordedHostAllocations { recorder =>
      allModes.foreach { case (useKudo, kudoMode) =>
        val bbMetrics = newMetrics()
        val refMetrics = newMetrics()
        val expected = new ArrayBuffer[(Option[Int], Option[String], Option[Long])]()
        val deser = new ArrayBuffer[ColumnarBatch]()
        val addrs = new ArrayBuffer[(Long, Long)]()
        val frameStreams = new ArrayBuffer[CountingByteBufInputStream]()
        var readAllocs = 0
        try {
          withTaskContext() { _ =>
            val wInst = newInst(bbMetrics, schema, useKudo, kudoMode)
            val rInst = newInst(bbMetrics, schema, useKudo, kudoMode)
            val refW = newInst(refMetrics, schema, useKudo, kudoMode)
            val refR = newInst(refMetrics, schema, useKudo, kudoMode)
            (0 until numFrames).foreach { idx =>
              withPartitionSlice(idx, useKudo, kudoMode) { (input, slice) =>
                expected ++= extractRows(input)
                val directBuf = makeFrameBuf(wInst, slice)
                try {
                  val baos = new ByteArrayOutputStream()
                  withResource(refW.serializeStream(baos))(_.writeValue(slice))
                  val refBytes = baos.toByteArray
                  assert(ByteBufUtil.getBytes(directBuf).sameElements(refBytes), s"frame $idx")
                  val bbIn = new CountingByteBufInputStream(directBuf)
                  frameStreams += bbIn
                  val beforeAllocs = recorder.count
                  rInst.deserializeStream(bbIn).asKeyValueIterator.foreach { kv =>
                    val cb = kv._2.asInstanceOf[ColumnarBatch]
                    readAllocs += (recorder.count - beforeAllocs)
                    kudoSpan(cb).foreach(addrs += _)
                    deser += cb
                  }
                  withResource(refR.deserializeStream(new ByteArrayInputStream(refBytes)))(
                    ds => assert(consumeBatchRows(ds.asKeyValueIterator) == 3, "ref batch rows"))
                } finally directBuf.release()
              }
            }
            assert(frameStreams.forall(_.closeCount == 1), "each frame must close at EOF")
            assert(bbMetrics(METRIC_DATA_SIZE).value > 0L, "serialized data size must be > 0")
            assert(bbMetrics(METRIC_DATA_SIZE).value == refMetrics(METRIC_DATA_SIZE).value, "size")
            assert(bbMetrics(METRIC_SHUFFLE_SER_STREAM_TIME).value > 0L, "ser time must be > 0")
            assert(bbMetrics(METRIC_SHUFFLE_DESER_STREAM_TIME).value > 0L, "deser time must be > 0")
            assert(bbMetrics(METRIC_SHUFFLE_STALLED_BY_INPUT_STREAM).value == 0L, "no stall wrap")
            assert(refMetrics(METRIC_SHUFFLE_STALLED_BY_INPUT_STREAM).value > 0L, "time normal I/O")
            if (useKudo) {
              assert(readAllocs == sampleCount + 1, s"expected ${sampleCount + 1} read allocs")
              assert(addrs(sampleCount + 1)._1 == addrs(sampleCount)._1 + addrs(sampleCount)._2,
                "consecutive Kudo frames after sampling should slice contiguously")
            }
          }
          assert(frameStreams.forall(_.closeCount == 1), "EOF must remove task-completion callback")
          withResource(GpuShuffleCoalesceUtils.getGpuShuffleCoalesceIterator(deser.iterator,
              Long.MaxValue, schema, CoalesceReadOption(useKudo, kudoMode, false),
              newMetrics()).toList) { batches =>
            deser.clear()
            assert(batches.flatMap(extractRows) == expected, "coalesced GPU rows mismatch")
          }
        } finally deser.safeClose()
      }
      assert(recorder.allClosed, "all host buffers must be closed")
    }
  }

  test("ByteBufInputStream skips read-ahead, 0-col, concurrent streams, and multi-task cleanup") {
    withRecordedHostAllocations { recorder =>
      allModes.foreach { case (useKudo, mode) =>
        val inst = newInst(dt = Array.empty, useKudo = useKudo, mode = mode)
        withTaskContext() { _ =>
          val buf = Unpooled.buffer(32)
          try withResource(inst.serializeStream(new ByteBufOutputStream(buf))) { out =>
            out.writeValue(new ColumnarBatch(Array.empty, 7))
            val firstLen = buf.readableBytes()
            out.writeValue(new ColumnarBatch(Array.empty, 13))
            val secondLen = buf.readableBytes() - firstLen
            val bbIn = new ByteBufInputStream(buf)
            val iter = inst.deserializeStream(bbIn).asKeyValueIterator
            assert(consumeBatchRows(iter) == 7, "first 0-col batch row count")
            assert(bbIn.available() == secondLen, "ByteBufInputStream must not read ahead")
            assert(consumeBatchRows(iter) == 13, "second 0-col batch row count")
            assert(!iter.hasNext, "expected EOF after second batch")
          } finally buf.release()
        }
      }
      val rInst = newInst()
      val wInst = newInst()
      withPartitionSlice(1, true, ShuffleKudoMode.GPU) { (_, slice) =>
        class TestFrame(repeats: Int = 2) {
          val buf: ByteBuf = makeFrameBuf(wInst, slice, repeats)
          val in = new CountingByteBufInputStream(buf, release = true)
          val ds = rInst.deserializeStream(in)
          lazy val it = ds.asKeyValueIterator
          def nextSpan(): (Long, Long) =
            withResource(it.next()._2.asInstanceOf[ColumnarBatch])(kudoSpan).get
        }
        val tc1 = new MockTaskContext(101L, 0)
        val tc2 = new MockTaskContext(102L, 0)
        try {
          TrampolineUtil.setTaskContext(tc1)
          val sA = new TestFrame()
          val sB = new TestFrame()
          (0 until 2).foreach { _ =>
            assert(consumeBatchRows(sA.it) == 3, "stream A rows")
            assert(consumeBatchRows(sB.it) == 3, "stream B rows")
          }
          assert(!sA.it.hasNext && sA.buf.refCnt() == 0, "stream A EOF should release ByteBuf")
          assert(!sB.it.hasNext && sB.buf.refCnt() == 0, "stream B EOF should release ByteBuf")
          val sClosed = new TestFrame()
          assert(consumeBatchRows(sClosed.it) == 3, "explicit close first batch")
          sClosed.ds.close()
          assert(sClosed.buf.refCnt() == 0, "explicit close must release ByteBuf")
          assert(sClosed.in.closeCount == 1, "explicit close should close stream once")
          val sTask1 = new TestFrame(3)
          assert(consumeBatchRows(sTask1.it) == 3, "task 1 mid-frame batch")
          TrampolineUtil.setTaskContext(tc2)
          (0 until sampleCount).foreach { _ =>
            val frame = new TestFrame(1)
            assert(consumeBatchRows(frame.it) == 3, "task 2 sample rows")
            assert(!frame.it.hasNext, "task 2 sample EOF")
          }
          val sTask2 = new TestFrame()
          val first = sTask2.nextSpan()
          assert(consumeBatchRows(sTask1.it) == 3, "task 1 can still read its own stream")
          tc1.markTaskComplete()
          assert(sClosed.in.closeCount == 1, "explicit close must remove task callback")
          assert(sTask1.buf.refCnt() == 0, "completing task 1 must close task 1 mid-frame stream")
          assert(sTask2.buf.refCnt() == 1, "completing task 1 must not close task 2 stream")
          assert(sTask2.nextSpan()._1 == first._1 + first._2,
            "completing task 1 must not close task 2 shared Kudo buffer")
          assert(!sTask2.it.hasNext && sTask2.buf.refCnt() == 0, "task 2 stream EOF cleanup")
        } finally Seq[AutoCloseable](() => tc1.markTaskComplete(), () => tc2.markTaskComplete(),
          () => TrampolineUtil.unsetTaskContext(), () => ScalableTaskCompletion.reset()).safeClose()
      }
      assert(recorder.allClosed, "completing task 2 must release task 2 shared Kudo buffer")
    }
  }
}
