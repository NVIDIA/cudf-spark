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

import java.util.concurrent.{CountDownLatch, CyclicBarrier, Executors, FutureTask, TimeUnit}

import ai.rapids.cudf.{ColumnVector, Cuda, DType, MemoryCleaner, Rmm, Scalar}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.RmmSpark
import org.scalatest.concurrent.Eventually.eventually
import org.scalatest.concurrent.PatienceConfiguration.{Interval, Timeout}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.time.{Millis, Seconds, Span}

import org.apache.spark.SparkConf
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.types._

class GpuScalarCacheSuite extends AnyFunSuite {
  private def cacheTest(size: Int, name: String)(body: => Unit): Unit = test(name) {
    val conf = new SparkConf().set(RapidsConf.SCALAR_CACHE_MAX_ENTRIES.key, size.toString)
    TestUtils.withGpuSparkSession(conf)(_ => body)
  }

  // Observe identity and native lifetime after releasing the caller's reference.
  private def lookup(value: Any, t: DataType): Scalar =
    withResource(GpuScalar.from(value, t))(identity)

  test("fixed-width values reuse exactly matching types and bits") {
    TestUtils.withGpuSparkSession(new SparkConf()) { _ =>
      def cached(v: Any, t: DataType): Scalar = {
        val first = lookup(v, t)
        assert(first.getScalarHandle != 0)
        withResource(GpuScalar(v, t))(other => assert(other.getBase eq first))
        first
      }
      cached(true, BooleanType)
      cached(1.toByte, ByteType)
      assert(cached(1.toByte, ShortType) eq cached(1.toShort, ShortType))
      assert(cached(1.toShort, IntegerType) eq cached(1.toByte, IntegerType))
      assert(cached(1.toByte, LongType) eq cached(1.toShort, LongType))
      assert(cached(1, LongType) eq cached(1L, LongType))
      assert(cached(1f, DoubleType) eq cached(1.0, DoubleType))
      assert(cached(1, IntegerType) ne cached(1, DateType))
      intercept[IllegalArgumentException](withResource(GpuScalar.from(1.0, IntegerType))(_ => ()))
      assert(cached(1, DateType).getType == DType.TIMESTAMP_DAYS)
      val ts = cached(1L, TimestampType)
      assert(ts.getType == DType.TIMESTAMP_MICROSECONDS)
      assert(ts ne cached(1L, LongType))
      assert(1.0 / cached(-0.0, DoubleType).getDouble == Double.NegativeInfinity)
      assert(1.0 / cached(0.0, DoubleType).getDouble == Double.PositiveInfinity)
      assert(cached(-0.0f, FloatType) ne cached(0.0f, FloatType))
      val nan = java.lang.Float.intBitsToFloat(0x7fc00001)
      assert(cached(nan, FloatType) ne cached(Float.NaN, FloatType))
      assert(cached(nan, FloatType) ne cached(1f, FloatType))
      val otherNan = java.lang.Double.longBitsToDouble(0x7ff8000000000001L)
      assert(cached(otherNan, DoubleType) ne cached(Double.NaN, DoubleType))
      val dec = cached(Decimal("1.23"), DecimalType(10, 2))
      assert(dec ne cached(Decimal("1.23"), DecimalType(18, 2)))
      assert(dec ne cached(Decimal("0.123"), DecimalType(10, 3)))
      assert(dec ne cached(Decimal("1.24"), DecimalType(10, 2)))
      cached(Decimal("123456789012345678901.00"), DecimalType(38, 2))
      assert(lookup(null, IntegerType).getScalarHandle == 0)
      assert(lookup("a", StringType).getScalarHandle == 0)
    }
  }

  private def drainWorker(): Unit = {
    Cuda.DEFAULT_STREAM.sync()
    eventually(Timeout(Span(30, Seconds)), Interval(Span(10, Millis))) {
      assert(!GpuScalarCache.hasPendingReap)
    }
  }

  private def withWorker[T](work: => T)(check: FutureTask[T] => Unit): Unit = {
    val task = new FutureTask[T](() => try work finally drainWorker())
    val worker = new Thread(task)
    worker.setDaemon(true)
    worker.start()
    try check(task) finally {
      if (!task.isDone) worker.interrupt()
      worker.join(30000)
      assert(!worker.isAlive)
    }
  }

  private def get(i: Int): Scalar = lookup(i, IntegerType)

  private def waitForReap(before: Long): Unit =
    eventually(Timeout(Span(30, Seconds)), Interval(Span(10, Millis))) {
      assert(GpuScalarCache.reapCount > before && !GpuScalarCache.hasPendingReap)
    }

  private def runPool(threads: Int)(whileAlive: => Unit = ()): Unit = {
    val pool = Executors.newFixedThreadPool(threads)
    val ready = new CyclicBarrier(threads)
    try {
      List.fill(threads)(pool.submit[Int](() => {
        assert(get(7) eq get(7))
        drainWorker()
        ready.await(30, TimeUnit.SECONDS)
      })).foreach(_.get(30, TimeUnit.SECONDS))
      whileAlive
    } finally {
      pool.shutdown()
      if (!pool.awaitTermination(30, TimeUnit.SECONDS)) {
        pool.shutdownNow()
        fail("Worker pool did not terminate within 30s")
      }
    }
  }

  private def pauseNextReap(
      timeoutMs: Long = 30000L): (CountDownLatch, CountDownLatch) = {
    val paused, resume = new CountDownLatch(1)
    GpuScalarCache.shutdown()
    GpuScalarCache.initialize(1, id => {
      paused.countDown()
      assert(resume.await(30, TimeUnit.SECONDS))
      if (Cuda.getDevice != id) Cuda.setDevice(id)
    }, owners = 2, timeoutMs = timeoutMs)
    (paused, resume)
  }

  cacheTest(1, "exited workers release their scalars and later workers still hit") {
    GpuScalarCache.initialize(1, owners = 4)
    val before = Rmm.getTotalBytesAllocated
    val reaps = GpuScalarCache.reapCount
    for (_ <- 1 to 8) withWorker(assert(get(7) eq get(7)))(_.get(30, TimeUnit.SECONDS))
    assert(GpuScalarCache.reapCount >= reaps + 7)
    val last = GpuScalarCache.reapCount
    assert(get(9) eq get(9))
    waitForReap(last)
    GpuScalarCache.shutdown()
    assert(Rmm.getTotalBytesAllocated == before)
  }

  cacheTest(1, "overflow with live owners bypasses lock until cooldown") {
    GpuScalarCache.initialize(1, owners = 2)
    val gate = new CyclicBarrier(2)
    def meet(): Unit = gate.await(30, TimeUnit.SECONDS)
    runPool(2) {
      assert(get(1).getScalarHandle == 0)
      withWorker(GpuScalarCache.synchronized {
        meet()
        meet()
      }) { task =>
        meet()
        assert(get(1).getScalarHandle == 0)
        meet()
        task.get(30, TimeUnit.SECONDS)
      }
    }
    val before = GpuScalarCache.reapCount
    for (_ <- 1 to 1023) assert(get(1).getScalarHandle == 0)
    assert(GpuScalarCache.reapCount == before)
    get(1)
    waitForReap(before)
    assert(get(1) eq get(1))
  }

  cacheTest(1, "overflow worker retries registration after the reaper frees a slot") {
    val (paused, resume) = pauseNextReap()
    val gate = new CyclicBarrier(2)
    def meet(): Unit = gate.await(30, TimeUnit.SECONDS)
    val kept = get(9)
    runPool(1)()
    val before = GpuScalarCache.reapCount
    withWorker {
      assert(get(1).getScalarHandle == 0)
      meet()
      assert(get(1).getScalarHandle == 0)
      meet()
      meet()
      val s = get(1)
      assert(s.getScalarHandle != 0 && (get(1) eq s))
    } { worker =>
      try {
        assert(paused.await(30, TimeUnit.SECONDS))
        GpuScalarCache.synchronized {
          meet()
          meet()
        }
      } finally resume.countDown()
      waitForReap(before)
      meet()
      worker.get(30, TimeUnit.SECONDS)
    }
    assert(get(9) eq kept)
  }

  cacheTest(1, "shutdown waits for detached scalars while registration proceeds") {
    val (paused, resume) = pauseNextReap()
    val stopping, shutdownReturned = new CountDownLatch(1)
    var dead: Scalar = null
    withWorker(get(7))(t => dead = t.get(30, TimeUnit.SECONDS))
    assert(get(7) ne dead)
    assert(paused.await(30, TimeUnit.SECONDS))
    withWorker {
      Thread.currentThread().interrupt()
      GpuScalarCache.shutdown { id =>
        if (Cuda.getDevice != id) Cuda.setDevice(id)
        stopping.countDown()
      }
      val interrupted = Thread.interrupted()
      val closedBeforeReturn = dead.getScalarHandle == 0
      shutdownReturned.countDown()
      assert(interrupted && closedBeforeReturn)
    } { task =>
      try {
        assert(stopping.await(30, TimeUnit.SECONDS) && dead.getScalarHandle != 0)
        assert(!shutdownReturned.await(200, TimeUnit.MILLISECONDS))
      } finally resume.countDown()
      assert(shutdownReturned.await(30, TimeUnit.SECONDS))
      task.get(30, TimeUnit.SECONDS)
    }
  }

  test("timed-out reaper drain aborts RMM teardown and blocks reinitialization until drained") {
    val conf = new SparkConf().set(RapidsConf.SCALAR_CACHE_MAX_ENTRIES.key, "1")
    TestUtils.withGpuSparkSession(conf) { _ =>
      val (paused, resume) = pauseNextReap(timeoutMs = 50)
      var dead: Scalar = null
      withWorker(get(7))(t => dead = t.get(30, TimeUnit.SECONDS))
      assert(get(7) ne dead)
      assert(paused.await(30, TimeUnit.SECONDS))
      try {
        val err = intercept[IllegalStateException](GpuDeviceManager.shutdown())
        assert(err.getMessage.contains("Timed out"))
        assert(Rmm.isInitialized && dead.getScalarHandle != 0)
        intercept[IllegalStateException](GpuScalarCache.initialize(1))
        intercept[IllegalStateException](GpuDeviceManager.initializeMemory(None))
        assert(get(1).getScalarHandle == 0)
      } finally {
        resume.countDown()
        drainWorker()
      }
      assert(dead.getScalarHandle == 0 && Rmm.isInitialized)
      GpuScalarCache.initialize(1)
      assert(get(1) eq get(1))
    }
    assert(!Rmm.isInitialized)
  }

  test("exit leak-check hook is skipped when device teardown does not finish") {
    TrampolineUtil.cleanupAnyExistingSession()
    var hookRuns = 0
    val hook = RapidsExecutorPlugin.leakCheckHook(() => hookRuns += 1)
    assert(GpuDeviceManager.isMemoryUninitialized)
    hook.run()
    assert(hookRuns == 1)
    val conf = new SparkConf().set(RapidsConf.SCALAR_CACHE_MAX_ENTRIES.key, "1")
    TestUtils.withGpuSparkSession(conf) { _ =>
      val (paused, resume) = pauseNextReap(timeoutMs = 50)
      var dead: Scalar = null
      withWorker(get(7))(t => dead = t.get(30, TimeUnit.SECONDS))
      assert(get(7) ne dead)
      assert(paused.await(30, TimeUnit.SECONDS))
      try {
        intercept[IllegalStateException](GpuDeviceManager.shutdown())
        assert(!GpuDeviceManager.isMemoryUninitialized)
        hook.run()
        assert(hookRuns == 1)
        RapidsExecutorPlugin.leakCheckHook(MemoryCleaner.removeDefaultShutdownHook()).run()
        assert(dead.getScalarHandle != 0)
      } finally {
        resume.countDown()
        drainWorker()
      }
      assert(dead.getScalarHandle == 0 && !GpuDeviceManager.isMemoryUninitialized)
      hook.run()
      assert(hookRuns == 1)
    }
    assert(!Rmm.isInitialized && GpuDeviceManager.isMemoryUninitialized)
    hook.run()
    assert(hookRuns == 2)
  }

  cacheTest(1, "concurrent misses and same-stream eviction after an async read") {
    val rows = 50000000
    val barrier = new CyclicBarrier(2)
    def meet(): Unit = barrier.await(30, TimeUnit.SECONDS)
    def miss(): Scalar = withResource(GpuScalarCache.get(IntegerType, 7) {
      assert(!Thread.holdsLock(GpuScalarCache))
      meet()
      Scalar.fromInt(7)
    })(identity)

    withWorker {
      val cold = miss()
      withResource(Scalar.fromInt(1)) { one =>
        withResource(ColumnVector.fromScalar(one, rows)) { col =>
          val held = GpuScalar.from(42, IntegerType)
          val result = withResource(held) { s =>
            withResource(col.add(s))(_ => Cuda.DEFAULT_STREAM.sync())
            meet()
            meet() // The other thread has evicted its copy.
            col.add(s)
          }
          withResource(result) { out =>
            withResource(GpuScalarCache.get(IntegerType, 1)(one.incRefCount()))(_ => ())
            withResource(Scalar.fromInt(999)) { _ =>
              meet()
              (cold, held, withResource(out.getScalarElement(rows - 1))(_.getInt))
            }
          }
        }
      }
    } { reader =>
      val cold = miss()
      meet()
      val other = withResource(GpuScalar.from(42, IntegerType)) { s =>
        lookup(9, IntegerType)
        meet()
        meet()
        s
      }
      withResource(Scalar.fromInt(999)) { _ =>
        val (first, held, last) = reader.get(30, TimeUnit.SECONDS)
        assert(last == 43 && other.getScalarHandle == 0 && held.getScalarHandle == 0)
        assert((first ne cold) && (held ne other))
      }
    }
  }

  cacheTest(4, "shutdown drains even when selecting the cached device fails") {
    val cached = lookup(7, IntegerType)
    assert(cached.getScalarHandle != 0)
    val late = withResource(GpuScalarCache.get(IntegerType, 8) {
      var selected = Cuda.getDevice + 1
      GpuScalarCache.shutdown { id =>
        selected = id
        throw new IllegalStateException("Simulated unavailable device")
      }
      assert(selected == Cuda.getDevice && cached.getScalarHandle == 0)
      GpuScalarCache.initialize(4) // The pending miss must not refill a detached LRU.
      Scalar.fromInt(8)
    })(identity)
    assert(late.getScalarHandle == 0)
  }

  test("four-partition GPU projection and literal lifetime across session restarts") {
    for (_ <- 1 to 2) {
      var first: Scalar = null
      val settings = new SparkConf().set("spark.sql.adaptive.enabled", "false")
      TestUtils.withGpuSparkSession(settings) { spark =>
        def query = spark.range(128).repartition(4).selectExpr("id + 17L", "id * 17L")
        spark.conf.set(RapidsConf.SQL_ENABLED.key, false)
        val cpu = query.collect().sortBy(_.getLong(0))
        spark.conf.set(RapidsConf.SQL_ENABLED.key, true)
        val gpu = query
        assert(cpu.sameElements(gpu.collect().sortBy(_.getLong(0))))
        val plan = gpu.queryExecution.executedPlan
        assert(plan.exists(_.isInstanceOf[GpuProjectExec]))
        assert(!plan.exists(_.expressions.exists(_.exists(_.isInstanceOf[GpuCpuBridgeExpression]))))
        first = lookup(17L, LongType)
        val lit = GpuLiteral(17L, LongType)
        withResource(lit.columnarEvalAny(null).asInstanceOf[GpuScalar]) { s =>
          assert((s.getBase eq first) && first.getScalarHandle != 0)
        }
      }
      assert(first.getScalarHandle == 0)
    }
  }

  for (size <- Seq(0, -1)) {
    cacheTest(size, s"capacity $size disables retention") {
      assert(lookup(1, IntegerType).getScalarHandle == 0)
    }
  }

  cacheTest(2, "eviction preserves a borrow of the least recently used scalar") {
    val first = get(1)
    val evicted = withResource(GpuScalar.from(2, IntegerType)) { held =>
      assert(get(2) eq held)
      assert(get(1) eq first)
      get(3)
      assert((get(1) eq first) && (get(2) ne held) && held.getInt == 2)
      held
    }
    assert(evicted.getScalarHandle == 0)
  }

  cacheTest(4, "retry and split retry release projection references") {
    RmmSpark.currentThreadIsDedicatedToTask(1)
    try {
      for (split <- Seq(false, true)) {
        val scalar = lookup(42, IntegerType)
        val before = Rmm.getTotalBytesAllocated
        var attempts = 0
        val pieces = GpuProjectExec.runStreamingWithSplitRetry(
          new JustRowsColumnarBatch(8), Seq.empty, batch => {
            attempts += 1
            if (attempts == 1) {
              if (split) RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId)
              else RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId)
            }
            GpuProjectExec.project(batch, Seq(GpuLiteral(42, IntegerType)))
          })
        val sizes = pieces.map { piece =>
          withResource(piece) { output =>
            val col = output.column(0).asInstanceOf[GpuColumnVector]
            withResource(col.getBase.getScalarElement(0))(s => assert(s.getInt == 42))
            output.numRows()
          }
        }.toList
        assert(attempts == (if (split) 3 else 2))
        assert(sizes == (if (split) List(4, 4) else List(8)))
        assert(lookup(42, IntegerType) eq scalar)
        assert(Rmm.getTotalBytesAllocated == before)
        (1 to 4).foreach(i => lookup(i, IntegerType))
        assert(scalar.getScalarHandle == 0)
      }
    } finally {
      RmmSpark.removeAllCurrentThreadAssociation()
    }
  }
}
