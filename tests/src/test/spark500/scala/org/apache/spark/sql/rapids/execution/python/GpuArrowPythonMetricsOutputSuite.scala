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
{"spark":["500"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids.execution.python

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, DataInputStream, DataOutputStream}
import java.io.IOException
import java.nio.channels.{SelectionKey, Selector, SocketChannel}
import java.nio.charset.StandardCharsets
import java.util.Collections
import java.util.concurrent.atomic.AtomicBoolean

import org.mockito.Mockito.{mockingDetails, when}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar.mock

import org.apache.spark.{SparkConf, SparkEnv, TaskContext}
import org.apache.spark.api.python._
import org.apache.spark.sql.rapids.execution.python.shims.GpuArrowPythonRunner
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.types.{IntegerType, StructField, StructType}

class GpuArrowPythonMetricsOutputSuite extends AnyFunSuite {
  private val memoryBytesSpilled = 123L
  private val diskBytesSpilled = 456L
  private val schema = StructType(Seq(StructField("a", IntegerType, nullable = false)))

  private class TestRunner extends GpuArrowPythonRunner(
      funcs = Seq(ChainedPythonFunctions(Seq(new SimplePythonFunction(
        Array.emptyByteArray,
        Collections.emptyMap[String, String](),
        Collections.emptyList[String](),
        "python",
        "3",
        Collections.emptyList(),
        null))) -> 0L),
      evalType = PythonEvalType.SQL_SCALAR_PANDAS_UDF,
      argOffsets = Array(Array(0)),
      pythonInSchema = schema,
      timeZoneId = "UTC",
      conf = Map.empty,
      maxBatchSize = 1024,
      pythonOutSchema = schema) {

    def newMockReaderInput(): ReaderInputStream = mock[ReaderInputStream]

    def newTestWriter(context: TaskContext): Writer = {
      newWriter(null, null, Iterator.empty, 0, context)
    }

    def newTestReader(
        stream: DataInputStream,
        context: TaskContext,
        readerInput: Option[ReaderInputStream] = None,
        writer: Writer = null): ReaderIterator = {
      val actualWriter = if (writer != null) writer else newTestWriter(context)
      newReaderIterator(
        stream,
        actualWriter,
        0L,
        null,
        null,
        None,
        new AtomicBoolean(true),
        context,
        readerInput)
    }

    def failWriterWithIdleTimeout(
        writer: Writer,
        cause: IOException,
        context: TaskContext): Unit = {
      val worker = mock[PythonWorker]
      when(worker.channel).thenReturn(mock[SocketChannel])
      when(worker.selector).thenReturn(mock[Selector])
      when(worker.selectionKey).thenReturn(mock[SelectionKey])
      val handle = mock[PythonWorkerHandle]
      when(handle.isAlive()).thenReturn(true)
      when(handle.destroy()).thenReturn(true)
      when(handle.terminationDiagnostics()).thenReturn(None)
      val idleTimeoutHandler = new BasePythonRunner.IdleTimeoutHandler(
        worker = worker,
        handle = Some(handle),
        idleTimeoutSeconds = 1L,
        killOnIdleTimeout = true,
        context = Some(context),
        loggerName = getClass.getName,
        workerName = "Python worker")
      idleTimeoutHandler.onIdleTimeout(hasInputs = true)
      writer.getClass
        .getMethod("pipelinedIdleTimeoutHandler_$eq", classOf[Option[_]])
        .invoke(writer, Some(idleTimeoutHandler))
      writer.getClass
        .getMethod("setException", classOf[Throwable], classOf[Boolean])
        .invoke(writer, cause, java.lang.Boolean.TRUE)
    }
  }

  test("Spark 5 Arrow reader consumes init response, enables input, and records metrics") {
    val context = new MockTaskContext(taskAttemptId = 1L, partitionId = 0)
    withTestSparkEnv {
      val runner = new TestRunner()
      val readerInput = runner.newMockReaderInput()
      val input = new ByteArrayInputStream(metricsStreamWithEndSignals())
      val reader = runner.newTestReader(new DataInputStream(input), context, Some(readerInput))

      assert(!reader.hasNext)
      assert(mockingDetails(readerInput).getInvocations.stream()
        .anyMatch(_.getMethod.getName.contains("enableInput")))
      assertResult(memoryBytesSpilled)(context.taskMetrics().memoryBytesSpilled)
      assertResult(diskBytesSpilled)(context.taskMetrics().diskBytesSpilled)
      assertResult(0)(input.available())
    }
  }

  test("Spark 5 Arrow reader surfaces init error without enabling reader input") {
    val context = new MockTaskContext(taskAttemptId = 1L, partitionId = 0)
    withTestSparkEnv {
      val runner = new TestRunner()
      val readerInput = runner.newMockReaderInput()
      val input = new ByteArrayInputStream(initErrorStream("boom during init"))
      val reader = runner.newTestReader(new DataInputStream(input), context, Some(readerInput))

      val ex = intercept[PythonException](reader.hasNext)
      assert(ex.getMessage.contains("boom during init"))
      assert(!mockingDetails(readerInput).getInvocations.stream()
        .anyMatch(_.getMethod.getName.contains("enableInput")))
    }
  }

  test("Spark 5 Arrow reader translates post-init writer I/O failure to idle timeout error") {
    val context = new MockTaskContext(taskAttemptId = 1L, partitionId = 0)
    withTestSparkEnv {
      val runner = new TestRunner()
      val writer = runner.newTestWriter(context)
      val readerInput = runner.newMockReaderInput()
      val writerFailure = new IOException("broken pipe while writing to worker")
      val input = new ByteArrayInputStream(initAndMetricsStream()) {
        private var injected = false

        override def read(b: Array[Byte], off: Int, len: Int): Int = {
          val n = super.read(b, off, len)
          if (!injected && available() == 0) {
            injected = true
            runner.failWriterWithIdleTimeout(writer, writerFailure, context)
          }
          n
        }
      }
      val reader = runner.newTestReader(
        new DataInputStream(input),
        context,
        Some(readerInput),
        writer)

      val ex = intercept[PythonWorkerException](reader.hasNext)
      assert(ex.getMessage.contains("idle timeout"))
      assertResult(Seq(writerFailure))(ex.getSuppressed.toSeq)
      assert(mockingDetails(readerInput).getInvocations.stream()
        .anyMatch(_.getMethod.getName.contains("enableInput")))
      assertResult(memoryBytesSpilled)(context.taskMetrics().memoryBytesSpilled)
      assertResult(diskBytesSpilled)(context.taskMetrics().diskBytesSpilled)
    }
  }

  private def writeInitResponse(dataOut: DataOutputStream, json: String): Unit = {
    val bytes = json.getBytes(StandardCharsets.UTF_8)
    dataOut.writeInt(SpecialLengths.START_OF_INIT_RESPONSE)
    dataOut.writeInt(bytes.length)
    dataOut.write(bytes)
  }

  private def initErrorStream(traceback: String): Array[Byte] = {
    val output = new ByteArrayOutputStream()
    val dataOut = new DataOutputStream(output)
    val payload =
      s"""{"error":{"message":"init failed","traceback":"$traceback",""" +
        """"errorClass":"RuntimeError","isPayloadError":false}}"""
    writeInitResponse(dataOut, payload)
    dataOut.flush()
    output.toByteArray
  }

  private def writeInitAndMetrics(dataOut: DataOutputStream): Unit = {
    val metrics =
      s"""{"bootTimestampMs":10,"initTimestampMs":20,"finishTimestampMs":30,""" +
        s""""pythonExecutionDurationMs":7,"memoryBytesSpilled":$memoryBytesSpilled,""" +
        s""""diskBytesSpilled":$diskBytesSpilled}"""
    val metricsBytes = metrics.getBytes(StandardCharsets.UTF_8)

    writeInitResponse(dataOut, "{}")
    dataOut.writeInt(SpecialLengths.METRICS_DATA)
    dataOut.writeInt(metricsBytes.length)
    dataOut.write(metricsBytes)
  }

  private def initAndMetricsStream(): Array[Byte] = {
    val output = new ByteArrayOutputStream()
    val dataOut = new DataOutputStream(output)

    writeInitAndMetrics(dataOut)
    dataOut.flush()
    output.toByteArray
  }

  private def metricsStreamWithEndSignals(): Array[Byte] = {
    val output = new ByteArrayOutputStream()
    val dataOut = new DataOutputStream(output)

    writeInitAndMetrics(dataOut)
    dataOut.writeInt(SpecialLengths.END_OF_DATA_SECTION)
    dataOut.writeInt(0)
    dataOut.writeInt(SpecialLengths.END_OF_STREAM)
    dataOut.flush()
    output.toByteArray
  }

  private def withTestSparkEnv(f: => Unit): Unit = {
    val previousEnv = SparkEnv.get
    val env = mock[SparkEnv]
    when(env.conf).thenReturn(new SparkConf(loadDefaults = false))
    SparkEnv.set(env)
    try {
      f
    } finally {
      SparkEnv.set(previousEnv)
    }
  }
}
