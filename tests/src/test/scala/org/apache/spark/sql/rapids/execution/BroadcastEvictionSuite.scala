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

package org.apache.spark.sql.rapids.execution

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, EOFException, ObjectInputStream,
  ObjectOutputStream}
import java.math.RoundingMode
import java.util.Arrays
import java.util.concurrent.{Callable, CountDownLatch, ExecutionException, Executors,
  ExecutorService, Future, TimeoutException, TimeUnit}
import java.util.concurrent.atomic.{AtomicInteger, AtomicReference}

import ai.rapids.cudf.{ColumnVector => CudfColumnVector, DType, HostColumnVector,
  HostMemoryAllocator, HostMemoryBuffer, JCudfSerialization, Rmm, RmmAllocationMode, Scalar,
  Table}
import ai.rapids.cudf.HostColumnVector.{BasicType, ListType, StructData}
import ai.rapids.cudf.JCudfSerialization.HostConcatResult
import com.nvidia.spark.rapids.{GpuColumnVector, GpuDeviceManager, GpuKryoRegistrator,
  GpuSemaphore, NoopMetric, SpillableColumnarBatch, SpillPriorities, TestUtils}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.CudfTestHelper.{withHostAllocator, withRecordedHostAllocations}
import com.nvidia.spark.rapids.jni.GpuRetryOOM
import com.nvidia.spark.rapids.spill.{DiskHandle, SpillableHostBufferHandle, SpillFramework,
  SpillUnitTestBase}
import org.scalatest.concurrent.Eventually
import org.scalatest.time.{Seconds, Span}

import org.apache.spark.{SparkConf, SparkEnv}
import org.apache.spark.serializer.KryoSerializer
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.AttributeReference
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.GpuTaskMetrics
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.types.{ArrayType, DataType, DecimalType, DoubleType, IntegerType,
  StringType, StructField, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Spark's `MemoryStore` serializes an evicted broadcast block while it holds the memory manager
 * lock, which GPU tasks may also need. Writing a broadcast that a task loaded onto the GPU must
 * therefore not wait for the GPU semaphore (https://github.com/NVIDIA/cudf-spark/issues/16460).
 * The broadcast keeps its host data after loading it onto the GPU, and writes that.
 */
class BroadcastEvictionSuite extends SpillUnitTestBase with Eventually {
  private var rmmWasInitialized = false

  override def beforeEach(): Unit = {
    // Tracks device allocations so tests can check that eviction makes none. Initialized before
    // the spill framework so that RMM also tracks its bounce buffers.
    if (!Rmm.isInitialized) {
      rmmWasInitialized = true
      Rmm.initialize(RmmAllocationMode.CUDA_DEFAULT, null, 512 * 1024 * 1024)
    }
    super.beforeEach()
    // The semaphore initializes the GPU for a task from the SparkEnv.
    SparkSession.builder.master("local[1]").appName(getClass.getSimpleName).getOrCreate()
    GpuDeviceManager.setRmmTaskInitEnabled(false)
    GpuSemaphore.shutdown()
    GpuSemaphore.initialize(maxConcurrentGpuTasksLimit = 1)
  }

  override def afterEach(): Unit = {
    try {
      GpuSemaphore.shutdown()
      SparkSession.getActiveSession.foreach(_.stop())
      SparkSession.clearActiveSession()
      super.afterEach()
    } finally {
      if (rmmWasInitialized) {
        rmmWasInitialized = false
        Rmm.shutdown()
      }
    }
  }

  private def buildBatch(): ColumnarBatch = {
    withResource(new Table.TestBuilder()
        .column(5, null.asInstanceOf[java.lang.Integer], 3, 1, 1, 1, 1, 1, 1, 1)
        .column("five", "two", null, null, "one", "one", "one", "one", "one", "one")
        .column(5.0, 2.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        .build()) { table =>
      GpuColumnVector.from(table, Array(IntegerType, StringType, DoubleType))
    }
  }

  /** A 4 MiB batch, much larger than the chunks cudf copies host data to a stream in. */
  private def buildLargeBatch(): ColumnarBatch = {
    val rows = 1 << 20
    withResource(Scalar.fromInt(0)) { zero =>
      withResource(CudfColumnVector.sequence(zero, rows)) { column =>
        withResource(new Table(column)) { table =>
          GpuColumnVector.from(table, Array(IntegerType))
        }
      }
    }
  }

  private def makeBroadcastBatch(
      gpuBatch: ColumnarBatch): SerializeConcatHostBuffersDeserializeBatch = {
    val attrs = GpuColumnVector.extractTypes(gpuBatch).map(t => AttributeReference("", t)())
    GpuBroadcastExchangeExecBase.makeBroadcastBatch(
      Array(TestUtils.sentToDriver(gpuBatch)), attrs, NoopMetric, NoopMetric, NoopMetric,
      SQLConf.get)
  }

  /** Run `body` on the host data `makeBroadcastBatch` concatenates for `gpuBatch`, built apart. */
  private def withConcatResult[T](gpuBatch: ColumnarBatch)(body: HostConcatResult => T): T = {
    val result = withResource(TestUtils.sentToDriver(gpuBatch)) { sent =>
      JCudfSerialization.concatToHostBuffer(Array(sent.header), Array(sent.buffer))
    }
    withResource(result)(body)
  }

  private def withBroadcast[T](b: SerializeConcatHostBuffersDeserializeBatch)
      (body: SerializeConcatHostBuffersDeserializeBatch => T): T = {
    try body(b) finally b.closeInternal()
  }

  private def write(broadcast: SerializeConcatHostBuffersDeserializeBatch): Array[Byte] = {
    val baos = new ByteArrayOutputStream()
    withResource(new ObjectOutputStream(baos)) { oos =>
      broadcast.doWriteObject(oos)
    }
    baos.toByteArray
  }

  private def read(
      bytes: Array[Byte],
      broadcast: SerializeConcatHostBuffersDeserializeBatch =
        new SerializeConcatHostBuffersDeserializeBatch(null, Seq.empty, 0, 0L))
      : SerializeConcatHostBuffersDeserializeBatch = {
    withResource(new ObjectInputStream(new ByteArrayInputStream(bytes))) { ois =>
      broadcast.doReadObject(ois)
    }
    broadcast
  }

  private def assertSameData(
      expected: ColumnarBatch,
      broadcast: SerializeConcatHostBuffersDeserializeBatch): Unit = {
    withResource(broadcast.batch.getColumnarBatch()) { actual =>
      TestUtils.compareBatches(expected, actual)
    }
  }

  /** Interrupt the tasks still running in `pool` and check that they stop. */
  private def stop(pool: ExecutorService): Unit = {
    pool.shutdownNow()
    assert(pool.awaitTermination(30, TimeUnit.SECONDS), "a task did not stop")
  }

  private def awaitOrFail[T](future: Future[T], failure: String): T = {
    try {
      future.get(30, TimeUnit.SECONDS)
    } catch {
      case _: TimeoutException => fail(failure)
    }
  }

  /** Run `body` while another task holds the only GPU permit. */
  private def whileGpuIsBusy[T](body: => T): T = {
    val holderContext = new MockTaskContext(taskAttemptId = 1, partitionId = 0)
    GpuSemaphore.acquireIfNecessary(holderContext)
    // Completing the holder releases its permit, which also ends a deadlock.
    try body finally holderContext.markTaskComplete()
  }

  /**
   * Run `body` like a `MemoryStore` eviction, on a task thread that holds the memory manager
   * lock, and check that it does not allocate device memory. `release` unblocks the paused task
   * that a stuck eviction may wait for.
   */
  private def evict[T](failure: String, release: () => Unit = () => ())(body: => T): T = {
    val pool = Executors.newSingleThreadExecutor()
    try {
      val evictor = pool.submit(new Callable[T] {
        override def call(): T = {
          val evictorContext = new MockTaskContext(taskAttemptId = 2, partitionId = 1)
          TrampolineUtil.setTaskContext(evictorContext)
          try {
            SparkEnv.get.memoryManager.synchronized {
              val allocated = Rmm.getTotalBytesAllocated
              Rmm.resetScopedMaximumBytesAllocated(allocated)
              val result = body
              assert(Rmm.getScopedMaximumBytesAllocated == allocated,
                "eviction allocated device memory")
              result
            }
          } finally {
            try evictorContext.markTaskComplete() finally TrampolineUtil.unsetTaskContext()
          }
        }
      })
      awaitOrFail(evictor, failure)
    } finally {
      // Interrupt a stuck eviction so that it releases the memory manager lock, release the paused
      // task that one blocked on a monitor waits for, and join the eviction so that it does not
      // outlive the test. Ignore the join's result to keep the deadlock failure.
      pool.shutdownNow()
      try release() finally pool.awaitTermination(30, TimeUnit.SECONDS)
    }
  }

  private val gpuDeadlock = "deadlock: eviction holds the memory manager lock and waits for the GPU"

  /** Number of spill handles on the device, in host memory, and on disk. */
  private def residency: (Int, Int, Int) = {
    val stores = SpillFramework.stores
    (stores.deviceStore.numHandles, stores.hostStore.numHandles, stores.diskStore.numHandles)
  }

  /** Spill the GPU batch of `broadcast` to host memory, or further to disk. */
  private def spillGpuBatch(
      broadcast: SerializeConcatHostBuffersDeserializeBatch,
      toDisk: Boolean): Unit = {
    val size = broadcast.batch.sizeInBytes
    assert(SpillFramework.stores.deviceStore.spill(size) > 0)
    if (toDisk) {
      assert(SpillFramework.stores.hostStore.spill(size) > 0)
    }
  }

  /** Wait until the thread in `thread` is in `state` with a stack frame matching `inStack`. */
  private def awaitThread(thread: AtomicReference[Thread], state: Thread.State, failure: String)
      (inStack: StackTraceElement => Boolean = _ => true): Unit = {
    eventually(timeout(Span(30, Seconds))) {
      val t = Option(thread.get())
      val waiting = t.exists(t => t.getState == state && t.getStackTrace.exists(inStack))
      assert(waiting, s"$failure (thread state: ${t.map(_.getState)})")
    }
  }

  /** Run `body` on a `pool` thread, recording that thread in `thread`. */
  private def submitRecorded[T](pool: ExecutorService, thread: AtomicReference[Thread])
      (body: => T): Future[T] = {
    pool.submit(new Callable[T] {
      override def call(): T = {
        thread.set(Thread.currentThread())
        body
      }
    })
  }

  /**
   * A broadcast read from `bytes` whose GPU build pauses until `mayBuild` is released, as a task
   * would while waiting for device memory.
   */
  private class PausedBuild(bytes: Array[Byte]) {
    val building = new CountDownLatch(1)
    val mayBuild = new CountDownLatch(1)
    val builds = new AtomicInteger(0)
    val broadcast: SerializeConcatHostBuffersDeserializeBatch = read(bytes,
      new SerializeConcatHostBuffersDeserializeBatch(null, Seq.empty, 0, 0L) {
        override protected def buildGpuBatch(): SpillableColumnarBatch = {
          builds.incrementAndGet()
          building.countDown()
          // Without a timeout, so it outlasts `evict`'s; `evict` or the test releases it
          mayBuild.await()
          super.buildGpuBatch()
        }
      })
  }

  Seq(("on the device", (1, 0, 0)), ("in host memory", (0, 1, 0)), ("on disk", (0, 0, 1))).foreach {
    case (location, expectedResidency) =>
      test(s"evicting a broadcast whose GPU batch is $location does not wait for the GPU") {
        withResource(buildBatch()) { expected =>
          withBroadcast(makeBroadcastBatch(expected)) { broadcast =>
            broadcast.batch
            if (expectedResidency._1 == 0) {
              spillGpuBatch(broadcast, toDisk = expectedResidency._3 == 1)
            }
            assert(residency == expectedResidency)
            // Evict it, then evict the reloaded copy before any task materializes it
            val (bytes, bytesAgain) = whileGpuIsBusy(evict(gpuDeadlock) {
              val bytes = write(broadcast)
              (bytes, withBroadcast(read(bytes))(write))
            })
            // Eviction leaves the GPU batch where it was
            assert(residency == expectedResidency)
            withBroadcast(read(bytes))(assertSameData(expected, _))
            withBroadcast(read(bytesAgain))(assertSameData(expected, _))
            assertSameData(expected, broadcast)
            // Evict a reloaded copy that a task materialized
            withBroadcast(read(bytes)) { reloaded =>
              reloaded.batch
              val bytesRebuilt = whileGpuIsBusy(evict(gpuDeadlock)(write(reloaded)))
              withBroadcast(read(bytesRebuilt))(assertSameData(expected, _))
            }
          }
        }
      }
  }

  Seq[(String, () => ColumnarBatch)](
    ("zero-row", () => GpuColumnVector.emptyBatchFromTypes(Array(IntegerType, DoubleType))),
    ("rows-only", () => new ColumnarBatch(Array.empty, 1234))).foreach { case (kind, build) =>
    test(s"evicting a materialized $kind broadcast does not wait for the GPU") {
      withResource(build()) { expected =>
        withBroadcast(makeBroadcastBatch(expected)) { broadcast =>
          broadcast.batch
          val bytes = whileGpuIsBusy(evict(gpuDeadlock)(write(broadcast)))
          withBroadcast(read(bytes))(assertSameData(expected, _))
        }
      }
    }
  }

  test("hostBatch of a materialized broadcast reads its host data") {
    withResource(buildBatch()) { expected =>
      withBroadcast(makeBroadcastBatch(expected)) { broadcast =>
        broadcast.batch
        spillGpuBatch(broadcast, toDisk = true)
        withResource(whileGpuIsBusy(evict("hostBatch waits for the GPU")(broadcast.hostBatch))) {
          actual =>
            // hostBatch leaves the GPU batch on disk
            assert(residency == ((0, 0, 1)))
            withResource(TestUtils.toHostBatch(expected)) { expectedHost =>
              TestUtils.compareBatches(expectedHost, actual)
            }
        }
      }
    }
  }

  test("evicting a broadcast does not wait for a task building its GPU batch") {
    withResource(buildBatch()) { expected =>
      val paused = new PausedBuild(withBroadcast(makeBroadcastBatch(expected))(write))
      val broadcast = paused.broadcast
      withBroadcast(broadcast) { _ =>
        val pool = Executors.newFixedThreadPool(2)
        try {
          val materializer = pool.submit(new Callable[SpillableColumnarBatch] {
            override def call(): SpillableColumnarBatch = broadcast.batch
          })
          assert(paused.building.await(30, TimeUnit.SECONDS))
          // A second task waits for that build instead of building again
          val waiterThread = new AtomicReference[Thread]()
          val waiter = submitRecorded(pool, waiterThread)(broadcast.batch)
          awaitThread(waiterThread, Thread.State.BLOCKED, "the second task did not wait")()
          val evicted = evict("deadlock: eviction waits for a task building the GPU batch",
            () => paused.mayBuild.countDown())(write(broadcast))
          paused.mayBuild.countDown()
          val built = awaitOrFail(materializer, "the task did not build the GPU batch")
          assert(awaitOrFail(waiter, "the second task did not get the GPU batch") eq built)
          assert(paused.builds.get == 1)
          withBroadcast(read(evicted))(assertSameData(expected, _))
          assertSameData(expected, broadcast)
        } finally {
          paused.mayBuild.countDown()
          stop(pool)
        }
      }
    }
  }

  test("closing a broadcast waits for a task building its GPU batch, then closes it") {
    withResource(buildBatch()) { expected =>
      val paused = new PausedBuild(withBroadcast(makeBroadcastBatch(expected))(write))
      val broadcast = paused.broadcast
      withBroadcast(broadcast) { _ =>
        val pool = Executors.newFixedThreadPool(2)
        try {
          val materializer = pool.submit(new Callable[SpillableColumnarBatch] {
            override def call(): SpillableColumnarBatch = broadcast.batch
          })
          assert(paused.building.await(30, TimeUnit.SECONDS))
          val closerThread = new AtomicReference[Thread]()
          val closer = submitRecorded(pool, closerThread)(broadcast.closeInternal())
          awaitThread(closerThread, Thread.State.BLOCKED,
            "closeInternal did not wait for the build")(_.getMethodName == "closeInternal")
          paused.mayBuild.countDown()
          awaitOrFail(materializer, "the task did not build the GPU batch")
          awaitOrFail(closer, "closeInternal did not finish")
          // closeInternal closed the GPU batch that the task built
          assert(residency == ((0, 0, 0)))
        } finally {
          paused.mayBuild.countDown()
          stop(pool)
        }
      }
    }
  }

  test("closing a broadcast while eviction writes it keeps the host data until the write ends") {
    withResource(buildLargeBatch()) { expected =>
      // Records the host buffer the broadcast's host data is in
      withRecordedHostAllocations { recorder =>
        withBroadcast(makeBroadcastBatch(expected)) { broadcast =>
          broadcast.batch
          val written = closeDuringEviction(broadcast)(
            whileWriting =
              assert(!recorder.allClosed, "the eviction does not hold the host buffer"),
            afterWrite =
              assert(recorder.allClosed, "the eviction did not release the host buffer"))
          withBroadcast(read(written))(assertSameData(expected, _))
        }
      }
    }
  }

  test("closing a broadcast does not block eviction while a hash build is in flight") {
    withResource(buildBatch()) { expected =>
      withBroadcast(makeBroadcastBatch(expected)) { broadcast =>
        broadcast.batch
        val building = new CountDownLatch(1)
        val mayBuild = new CountDownLatch(1)
        val builderContext = new MockTaskContext(taskAttemptId = 3, partitionId = 2)
        val closerThread = new AtomicReference[Thread]()
        val pool = Executors.newFixedThreadPool(2)
        try {
          // A task pauses while building a hash table from the broadcast, then fails
          val builder = pool.submit(new Callable[Unit] {
            override def call(): Unit = {
              TrampolineUtil.setTaskContext(builderContext)
              try {
                val key = HashBuildKey(Seq.empty, Seq.empty, compareNullsEqual = false,
                  filterOutNulls = false)
                broadcast.hashBuildCache.getOrBuild(key, HashBuildMetrics()) {
                  building.countDown()
                  // Without a timeout, so it outlasts `evict`'s; `evict` or the test releases it
                  mayBuild.await()
                  throw new IllegalStateException("test hash build")
                }
              } finally {
                TrampolineUtil.unsetTaskContext()
              }
            }
          })
          assert(building.await(30, TimeUnit.SECONDS))
          val closer = submitRecorded(pool, closerThread)(broadcast.closeInternal())
          awaitThread(closerThread, Thread.State.WAITING,
            "closeInternal did not wait for the hash build")(
            _.getClassName == classOf[HashBuildCache].getName)
          // The close marked the broadcast closed before it waited, so the write fails at once
          evict("deadlock: closing the broadcast holds its locks while waiting for a hash build",
            () => mayBuild.countDown())(intercept[IllegalStateException](write(broadcast)))
          mayBuild.countDown()
          awaitOrFail(closer, "closeInternal did not finish")
          intercept[ExecutionException](builder.get(30, TimeUnit.SECONDS))
        } finally {
          mayBuild.countDown()
          try stop(pool) finally builderContext.markTaskComplete()
        }
      }
    }
  }

  /** Ints, strings and decimals with nulls, and a list and a struct column, in 6 rows. */
  private def buildNestedBatch(): ColumnarBatch = {
    val listType = new ListType(true, new BasicType(true, DType.INT32))
    val structType = new HostColumnVector.StructType(true,
      new BasicType(true, DType.INT32), new BasicType(true, DType.STRING))
    withResource(new Table.TestBuilder()
        .column(5, null.asInstanceOf[java.lang.Integer], 3, 1, 1, 7)
        .column("five", "two", null, null, "one", "seven")
        .decimal64Column(-5, RoundingMode.UNNECESSARY, 0, null, -1.4, 10.123, 3.0, 2.5)
        .column(listType, Arrays.asList[Integer](1, 2), null, Arrays.asList[Integer](),
          Arrays.asList[Integer](3, null), Arrays.asList[Integer](4),
          Arrays.asList[Integer](5, 6, 7))
        .column(structType, new StructData(Int.box(1), "a"), null, new StructData(null, "c"),
          new StructData(Int.box(4), null), new StructData(Int.box(5), "e"),
          new StructData(Int.box(6), "f"))
        .build()) { table =>
      GpuColumnVector.from(table, Array[DataType](IntegerType, StringType, DecimalType(10, 5),
        ArrayType(IntegerType),
        StructType(Seq(StructField("i", IntegerType), StructField("s", StringType)))))
    }
  }

  private def isSpillable(broadcast: SerializeConcatHostBuffersDeserializeBatch): Boolean =
    broadcast.data.isInstanceOf[SpillableHostData]

  /** Spill the host copy that an executor's `broadcast` read to disk. */
  private def spillHostCopy(broadcast: SerializeConcatHostBuffersDeserializeBatch): Unit = {
    assert(isSpillable(broadcast))
    val (device, host, disk) = residency
    assert(SpillFramework.stores.hostStore.spill(broadcast.dataSize) > 0)
    assert(residency == ((device, host - 1, disk + 1)))
  }

  /** Run `body` as a JVM whose executor plugin did not initialize the spill framework would. */
  private def withoutSpillFramework[T](body: => T): T = {
    val stores = SpillFramework.storesInternal
    SpillFramework.storesInternal = null
    try body finally SpillFramework.storesInternal = stores
  }

  /**
   * Start writing `broadcast` on `pool`, as an eviction does, and wait until the write pauses at
   * its first write after the `ObjectOutputStream` header, with most of the host data still to
   * copy.
   */
  private def startPausedEviction(
      pool: ExecutorService,
      broadcast: SerializeConcatHostBuffersDeserializeBatch,
      pausing: PausingStream): Future[Unit] = {
    val writer = pool.submit(new Callable[Unit] {
      override def call(): Unit = withResource(new ObjectOutputStream(pausing)) { oos =>
        pausing.pauseNextWrite.set(true)
        broadcast.doWriteObject(oos)
      }
    })
    assert(pausing.writing.await(30, TimeUnit.SECONDS))
    writer
  }

  /**
   * Close `broadcast` while an eviction pauses in its write, run `whileWriting`, let the eviction
   * finish, and run `afterWrite`. Returns the bytes the eviction wrote.
   */
  private def closeDuringEviction(broadcast: SerializeConcatHostBuffersDeserializeBatch)(
      whileWriting: => Unit, afterWrite: => Unit): Array[Byte] = {
    val written = new ByteArrayOutputStream()
    val pausing = new PausingStream(written)
    val pool = Executors.newSingleThreadExecutor()
    try {
      val writer = startPausedEviction(pool, broadcast, pausing)
      broadcast.closeInternal()
      whileWriting
      pausing.mayWrite.countDown()
      awaitOrFail(writer, "the eviction did not finish writing")
      afterWrite
      written.toByteArray
    } finally {
      // On failure, interrupt the paused writer rather than let it write closed host data
      stop(pool)
    }
  }

  /** Pauses an allocation of `size` bytes until `mayAllocate` is released. */
  private class PausingAllocator(delegate: HostMemoryAllocator, size: Long)
      extends HostMemoryAllocator {
    val allocating = new CountDownLatch(1)
    val mayAllocate = new CountDownLatch(1)

    private def pause(amount: Long): Unit = {
      if (amount == size) {
        allocating.countDown()
        assert(mayAllocate.await(30, TimeUnit.SECONDS))
      }
    }

    override def allocate(amount: Long, preferPinned: Boolean): HostMemoryBuffer = {
      pause(amount)
      delegate.allocate(amount, preferPinned)
    }

    override def allocate(amount: Long): HostMemoryBuffer = {
      pause(amount)
      delegate.allocate(amount)
    }
  }

  Seq[(String, () => ColumnarBatch)](
    ("ints, strings, decimals, lists and structs", () => buildNestedBatch()),
    ("zero rows", () => GpuColumnVector.emptyBatchFromTypes(Array(IntegerType, StringType))),
    ("rows only", () => new ColumnarBatch(Array.empty, 1234))).foreach { case (kind, build) =>
    test(s"an executor's copy of a broadcast of $kind writes the bytes it read") {
      withResource(build()) { expected =>
        val bytes = withBroadcast(makeBroadcastBatch(expected))(write)
        for (built <- Seq(false, true); onDisk <- Seq(false, true)) {
          withClue(s"GPU batch built: $built, copy on disk: $onDisk") {
            withRecordedHostAllocations { recorder =>
              withBroadcast(read(bytes)) { copy =>
                assert(isSpillable(copy) == (expected.numCols() > 0 && expected.numRows() > 0))
                if (built) {
                  assertSameData(expected, copy)
                }
                if (onDisk && isSpillable(copy)) {
                  spillHostCopy(copy)
                }
                assert(write(copy).sameElements(bytes))
                assertSameData(expected, copy)
              }
              // Including the buffer that a build from disk reads the copy into
              assert(recorder.allClosed, "a host buffer is still open")
            }
          }
        }
        // With no spill framework, the copy is a plain host buffer, written concatenated
        val rewritten = withBroadcast(withoutSpillFramework(read(bytes))) { copy =>
          assert(copy.data == null || copy.data.isInstanceOf[RefCountedHostConcatResult])
          val rewritten = withoutSpillFramework(write(copy))
          assertSameData(expected, copy)
          rewritten
        }
        withBroadcast(read(rewritten))(assertSameData(expected, _))
      }
    }
  }

  test("an executor records a table header's bytes as it reads them") {
    withResource(buildBatch()) { expected =>
      withConcatResult(expected) { result =>
        val stream = new ByteArrayOutputStream()
        JCudfSerialization.writeConcatedStream(
          Array(result.getTableHeader), Array(result.getHostBuffer), stream)
        val serialized = stream.toByteArray
        val in = new ByteArrayInputStream(serialized)
        val (header, headerBytes) = SerializedHostTableUtils.readTableHeaderAndBytes(in)
        assertResult(header.getSerializedHeaderSizeInBytes)(headerBytes.length)
        assert(headerBytes.sameElements(serialized.take(headerBytes.length)))
        // The stream is left at the table's data
        assertResult(header.getDataLen)(in.available())
        // A header cut short fails instead of returning part of a header
        intercept[EOFException] {
          SerializedHostTableUtils.readTableHeaderAndBytes(
            new ByteArrayInputStream(serialized.take(headerBytes.length - 1)))
        }
      }
    }
  }

  test("an executor's copy is one host handle, which spills before task data") {
    // A handle of `priority` and its buffer, whose ref count falls to 0 when the handle spills
    def handle(priority: Long): (SpillableHostBufferHandle, HostMemoryBuffer) =
      closeOnExcept(HostMemoryBuffer.allocate(64)) { buffer =>
        (hostHandleAt(buffer, priority), buffer)
      }
    withResource(buildBatch()) { expected =>
      val bytes = withBroadcast(makeBroadcastBatch(expected))(write)
      Seq(false, true).foreach { inTask =>
        withClue(s"read in a task: $inTask") {
          // Two handles that spill just before the copy and just after it
          val (firstHandle, first) = handle(SpillPriorities.BROADCAST_HOST_COPY_PRIORITY - 1)
          val (lastHandle, last) = closeOnExcept(firstHandle) { _ =>
            handle(SpillPriorities.BROADCAST_HOST_COPY_PRIORITY + 1)
          }
          withResource(Seq(firstHandle, lastHandle)) { _ =>
            val (device, host, disk) = residency
            val copy = if (inTask) {
              TestUtils.withTaskContext(new MockTaskContext(taskAttemptId = 4, partitionId = 3)) {
                read(bytes)
              }
            } else {
              read(bytes)
            }
            withBroadcast(copy) { _ =>
              assert(residency == ((device, host + 1, disk)))
              // Each spill takes one handle, in priority order
              assert(SpillFramework.stores.hostStore.spill(1) > 0)
              assert(first.getRefCount == 0, "the first handle did not spill first")
              assert(SpillFramework.stores.hostStore.spill(1) > 0)
              assert(last.getRefCount == 1, "a handle of a later priority spilled before the copy")
              assert(residency == ((device, host - 1, disk + 2)))
              assertSameData(expected, copy)
            }
          }
        }
      }
    }
  }

  test("an executor allocates its copy pageable first, and as before with no spill framework") {
    withResource(buildBatch()) { expected =>
      val bytes = withBroadcast(makeBroadcastBatch(expected))(write)
      // The preference `HostMemoryBuffer.allocate` passes when its caller names none
      val defaultPreferPinned = withRecordedHostAllocations { recorder =>
        withResource(HostMemoryBuffer.allocate(1))(_ => recorder.requests.head._2)
      }
      withRecordedHostAllocations { recorder =>
        withBroadcast(read(bytes)) { copy =>
          assertResult(Seq((copy.dataSize, Some(false))))(recorder.requests)
        }
      }
      withRecordedHostAllocations { recorder =>
        withBroadcast(withoutSpillFramework(read(bytes))) { copy =>
          assertResult(Seq((copy.dataSize, defaultPreferPinned)))(recorder.requests)
        }
      }
    }
  }

  test("evicting an executor's copy from disk allocates nothing and does not wait for a build") {
    withResource(buildBatch()) { expected =>
      val bytes = withBroadcast(makeBroadcastBatch(expected))(write)
      val paused = new PausedBuild(bytes)
      withBroadcast(paused.broadcast) { broadcast =>
        spillHostCopy(broadcast)
        val pool = Executors.newSingleThreadExecutor()
        try {
          val builder = pool.submit(new Callable[SpillableColumnarBatch] {
            override def call(): SpillableColumnarBatch = broadcast.batch
          })
          // The paused build holds `materializeLock`, and another task the only GPU permit
          assert(paused.building.await(30, TimeUnit.SECONDS))
          val evicted = withRecordedHostAllocations { recorder =>
            whileGpuIsBusy(evict(
              "deadlock: eviction of a copy on disk waits for a task building its GPU batch",
              () => paused.mayBuild.countDown()) {
              val evicted = write(broadcast)
              // Checked before `evict` lets the build go on
              assertResult(Seq.empty, "eviction allocated host memory")(recorder.requests)
              evicted
            })
          }
          assert(evicted.sameElements(bytes))
          paused.mayBuild.countDown()
          awaitOrFail(builder, "the task did not build the GPU batch from disk")
          assertSameData(expected, broadcast)
        } finally {
          paused.mayBuild.countDown()
          stop(pool)
        }
      }
    }
  }

  test("a build from disk waits for an eviction reading the same file, and both finish") {
    withResource(buildLargeBatch()) { expected =>
      val bytes = withBroadcast(makeBroadcastBatch(expected))(write)
      withBroadcast(read(bytes)) { broadcast =>
        spillHostCopy(broadcast)
        val written = new ByteArrayOutputStream()
        val pausing = new PausingStream(written)
        val builderThread = new AtomicReference[Thread]()
        val pool = Executors.newFixedThreadPool(2)
        try {
          // Pauses the eviction while it reads the copy's file
          val writer = startPausedEviction(pool, broadcast, pausing)
          val builder = submitRecorded(pool, builderThread)(broadcast.batch)
          awaitThread(builderThread, Thread.State.BLOCKED,
            "the build did not wait for the eviction's read")(
            _.getClassName == classOf[DiskHandle].getName)
          pausing.mayWrite.countDown()
          awaitOrFail(writer, "the eviction did not finish")
          awaitOrFail(builder, "the task did not build the GPU batch from disk")
          assert(written.toByteArray.sameElements(bytes))
          assertSameData(expected, broadcast)
        } finally {
          pausing.mayWrite.countDown()
          stop(pool)
        }
      }
    }
  }

  Seq(("in host memory", false), ("on disk", true)).foreach { case (location, onDisk) =>
    test(s"closing a broadcast while eviction writes its copy $location keeps the copy until " +
        "the write ends") {
      withResource(buildLargeBatch()) { expected =>
        val bytes = withBroadcast(makeBroadcastBatch(expected))(write)
        withBroadcast(read(bytes)) { broadcast =>
          if (onDisk) {
            spillHostCopy(broadcast)
          }
          val held = residency
          val written = closeDuringEviction(broadcast)(
            whileWriting = assert(residency == held, "the eviction does not hold the copy"),
            afterWrite = assert(residency == ((0, 0, 0)), "the eviction did not release the copy"))
          assert(written.sameElements(bytes))
        }
      }
    }
  }

  test("hostBatch reads an executor's copy from disk outside a task and the broadcast's monitor") {
    withResource(buildBatch()) { expected =>
      val bytes = withBroadcast(makeBroadcastBatch(expected))(write)
      withRecordedHostAllocations { recorder =>
        withBroadcast(read(bytes)) { broadcast =>
          spillHostCopy(broadcast)
          withHostAllocator(new PausingAllocator(_, broadcast.dataSize)) { allocator =>
            val pool = Executors.newSingleThreadExecutor()
            try {
              // A thread with no task reads the copy, and pauses at its host allocation
              val reader = pool.submit(new Callable[ColumnarBatch] {
                override def call(): ColumnarBatch = broadcast.hostBatch
              })
              assert(allocator.allocating.await(30, TimeUnit.SECONDS))
              // Eviction takes the broadcast's monitor, and reads the same file
              val evicted = evict(
                "deadlock: hostBatch holds the broadcast's monitor while it reads",
                () => allocator.mayAllocate.countDown())(write(broadcast))
              assert(evicted.sameElements(bytes))
              allocator.mayAllocate.countDown()
              withResource(awaitOrFail(reader, "hostBatch did not finish")) { actual =>
                withResource(TestUtils.toHostBatch(expected)) { expectedHost =>
                  TestUtils.compareBatches(expectedHost, actual)
                }
              }
            } finally {
              allocator.mayAllocate.countDown()
              stop(pool)
            }
          }
        }
        // Including the buffer that hostBatch reads the copy into
        assert(recorder.allClosed, "a host buffer is still open")
      }
    }
  }

  test("closing an executor's copy after the spill framework shut down frees nothing twice") {
    withResource(buildBatch()) { expected =>
      val bytes = withBroadcast(makeBroadcastBatch(expected))(write)
      val copy = read(bytes)
      assertSameData(expected, copy)
      // Executor shutdown closes every handle before a finalizer can close the broadcast
      SpillFramework.shutdown()
      copy.closeInternal()
    }
  }

  test("a broadcast built on the driver keeps a plain host buffer, and writes it as before") {
    withResource(buildBatch()) { expected =>
      withBroadcast(makeBroadcastBatch(expected)) { broadcast =>
        assert(residency == ((0, 0, 0)))
        val stream = new ByteArrayOutputStream()
        withConcatResult(expected) { result =>
          withResource(new ObjectOutputStream(stream)) { oos =>
            JCudfSerialization.writeConcatedStream(
              Array(result.getTableHeader), Array(result.getHostBuffer), oos)
            oos.writeObject(GpuColumnVector.extractTypes(expected))
          }
        }
        assert(write(broadcast).sameElements(stream.toByteArray))
      }
    }
  }

  test("an executor's copy round-trips through the serializer that Kryo registers") {
    withResource(buildBatch()) { expected =>
      val conf = new SparkConf().set("spark.kryo.registrator", classOf[GpuKryoRegistrator].getName)
      val kryo = new KryoSerializer(conf).newInstance()
      withBroadcast(makeBroadcastBatch(expected)) { broadcast =>
        val copy = kryo.deserialize[SerializeConcatHostBuffersDeserializeBatch](
          kryo.serialize(broadcast))
        withBroadcast(copy) { _ =>
          spillHostCopy(copy)
          withBroadcast(kryo.deserialize[SerializeConcatHostBuffersDeserializeBatch](
            kryo.serialize(copy)))(assertSameData(expected, _))
          assertSameData(expected, copy)
        }
      }
    }
  }

  test("asRDD builds each task's own spillable copy under retry, and closes it at task end") {
    withResource(buildBatch()) { expected =>
      val bytes = withBroadcast(makeBroadcastBatch(expected))(write)
      withBroadcast(read(bytes, new RetryOnceBroadcast)) { broadcast =>
        val sc = SparkSession.active.sparkContext
        val broadcastVar = sc.broadcast[Any](broadcast)
        try {
          val handles = SpillFramework.stores.hostStore.numHandles
          RetryOnceBroadcast.builds.set(0)
          val seen = GpuBroadcastHelper.asRDD(sc, broadcastVar).mapPartitions { batches =>
            // The task deserialized its copy before it computes the partition
            val taskHandles = SpillFramework.stores.hostStore.numHandles
            batches.map(batch => withResource(batch)(b => (b.numRows(), taskHandles)))
          }.collect()
          assertResult(Seq((expected.numRows(), handles + 1)))(seen.toSeq)
          assertResult(2, "the build was not retried")(RetryOnceBroadcast.builds.get)
          assertResult(handles, "the task's copy outlived the task")(
            SpillFramework.stores.hostStore.numHandles)
        } finally {
          broadcastVar.destroy()
        }
      }
    }
  }

  test("a broadcast copy's spill and its build from disk count in the broadcast task metrics") {
    withResource(buildBatch()) { expected =>
      val bytes = withBroadcast(makeBroadcastBatch(expected))(write)
      // Uncompressed, so that a spill writes as many bytes as the copy holds
      withDiskStore(new SparkConf(false).set("spark.shuffle.spill.compress", "false")) { _ =>
        TestUtils.withTaskContext(new MockTaskContext(taskAttemptId = 5, partitionId = 4),
            completesTask = true) {
          val metrics = new GpuTaskMetrics
          GpuTaskMetrics.registerOnTask(metrics)
          // Another host handle, which spills before the copy
          val other = closeOnExcept(HostMemoryBuffer.allocate(64)) { buffer =>
            hostHandleAt(buffer, SpillPriorities.BROADCAST_HOST_COPY_PRIORITY - 1)
          }
          withResource(other) { _ =>
            withBroadcast(read(bytes)) { copy =>
              assert(SpillFramework.stores.hostStore.spill(1) > 0)
              withResource(other.materialize())(_ => ())
              assertResult(0L)(metrics.getBroadcastSpillToDiskBytes)
              assertResult(0L)(metrics.getBroadcastBuildReadTime)
              spillHostCopy(copy)
              assertResult(copy.dataSize)(metrics.getBroadcastSpillToDiskBytes)
              assertSameData(expected, copy)
              assert(metrics.getBroadcastBuildReadTime > 0L)
            }
          }
        }
      }
    }
  }
}

/** A broadcast whose first GPU build in this JVM fails with a retry OOM. */
class RetryOnceBroadcast
    extends SerializeConcatHostBuffersDeserializeBatch(null, Seq.empty, 0, 0L) {
  override protected def buildGpuBatch(): SpillableColumnarBatch = {
    if (RetryOnceBroadcast.builds.incrementAndGet() == 1) {
      throw new GpuRetryOOM("injected by the test")
    }
    super.buildGpuBatch()
  }
}

object RetryOnceBroadcast {
  val builds = new AtomicInteger(0)
}
