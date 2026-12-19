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

import java.util.concurrent.{CountDownLatch, CyclicBarrier, FutureTask, TimeUnit}

import ai.rapids.cudf.{ColumnVector, Cuda, DType, Rmm, Scalar}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.RmmSpark
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.{SparkConf, TaskContext}
import org.apache.spark.sql.types._

class GpuScalarCacheSuite extends AnyFunSuite {
  private def conf(size: Int): SparkConf =
    new SparkConf().set(RapidsConf.SCALAR_CACHE_MAX_ENTRIES.key, size.toString)

  // Observe identity and native lifetime after releasing the caller's reference.
  private def lookup(value: Any, t: DataType): Scalar =
    withResource(GpuScalar.from(value, t))(identity)

  test("fixed-width values reuse exactly matching types and bits") {
    TestUtils.withGpuSparkSession(new SparkConf()) { _ =>
      def cached(v: Any, t: DataType): Scalar = {
        val first = lookup(v, t)
        assert(first.getScalarHandle != 0)
        withResource(GpuScalar(v, t)) { other =>
          assert(other.getBase eq first)
        }
        first
      }
      cached(true, BooleanType)
      assert(cached(1.toByte, ShortType) eq cached(1.toShort, ShortType))
      assert(cached(1.toShort, IntegerType) eq cached(1.toByte, IntegerType))
      assert(cached(1.toByte, LongType) eq cached(1.toShort, LongType))
      assert(cached(1, LongType) eq cached(1L, LongType))
      assert(cached(1f, DoubleType) eq cached(1.0, DoubleType))
      assert(cached(1, IntegerType) ne cached(1, DateType))
      assert(cached(1, DateType).getType == DType.TIMESTAMP_DAYS)
      val ts = cached(1L, TimestampType)
      assert(ts.getType == DType.TIMESTAMP_MICROSECONDS)
      assert(ts ne cached(1L, LongType))
      assert(ts ne cached(1L, DataType.fromJson("\"timestamp_ntz\"")))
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

  test("concurrent misses and eviction while another stream reads a borrowed scalar") {
    TestUtils.withGpuSparkSession(conf(256)) { _ =>
      val device = Cuda.getDevice
      val rows = 50000000
      val barrier = new CyclicBarrier(2)
      val queued = new CountDownLatch(1)
      def rendezvous(): Unit = barrier.await(30, TimeUnit.SECONDS)
      def miss(): Scalar = withResource(GpuScalarCache.get(IntegerType, 7) {
        assert(!Thread.holdsLock(GpuScalarCache))
        rendezvous()
        Scalar.fromInt(7)
      })(identity)

      val reader = new FutureTask[(Scalar, Scalar, Int)](() => {
        Cuda.setDevice(device)
        val cold = miss()
        val ones = withResource(Scalar.fromInt(1))(ColumnVector.fromScalar(_, rows))
        withResource(ones) { col =>
          val held = GpuScalar.from(42, IntegerType)
          val result = withResource(held) { s =>
            withResource(col.add(s))(_ => Cuda.DEFAULT_STREAM.sync())
            rendezvous() // Warmed up, still borrowing 42.
            rendezvous() // The other thread has evicted 42.
            col.add(s)
          }
          withResource(result) { out =>
            queued.countDown()
            (cold, held, withResource(out.getScalarElement(rows - 1))(_.getInt))
          }
        }
      })
      new Thread(reader).start()
      val cold = miss()
      rendezvous()
      val other = withResource(GpuScalar.from(42, IntegerType)) { s =>
        (1000 until 1256).foreach(i => lookup(i, IntegerType))
        rendezvous()
        assert(queued.await(30, TimeUnit.SECONDS))
        s
      }
      withResource(Scalar.fromInt(999)) { _ =>
        val (first, held, last) = reader.get(30, TimeUnit.SECONDS)
        assert(last == 43)
        assert(other.getScalarHandle == 0)
        assert((first ne cold) == Cuda.isPtdsEnabled)
        assert((held ne other) == Cuda.isPtdsEnabled)
        assert((held.getScalarHandle != 0) == Cuda.isPtdsEnabled)
        GpuScalarCache.shutdown()
        assert(held.getScalarHandle == 0)
      }
    }
  }

  test("shutdown releases entries and prevents a pending miss from refilling the cache") {
    TestUtils.withGpuSparkSession(conf(4)) { _ =>
      val cached = lookup(7, IntegerType)
      assert(cached.getScalarHandle != 0)
      val late = withResource(GpuScalarCache.get(IntegerType, 8) {
        GpuScalarCache.shutdown()
        // Check before the leak cleaner can reclaim a missed reference at session stop.
        assert(cached.getScalarHandle == 0)
        Scalar.fromInt(8)
      })(identity)
      assert(late.getScalarHandle == 0)
    }
  }

  test("four partitions reuse literals per thread across session restarts") {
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
        val handles = gpu.rdd.mapPartitions { rows =>
          rows.foreach(_ => ())
          GpuSemaphore.acquireIfNecessary(TaskContext.get())
          try {
            val lit = GpuLiteral(17L, LongType)
            withResource(lit.columnarEvalAny(null).asInstanceOf[GpuScalar]) { s =>
              Iterator.single((Thread.currentThread().getId, s.getBase.getScalarHandle))
            }
          } finally {
            GpuSemaphore.releaseIfNecessary(TaskContext.get())
          }
        }.collect()
        assert(first.getScalarHandle != 0)
        assert(handles.length == 4 && handles.forall(_._2 != 0))
        assert(handles.groupBy(_._1).values.forall(_.map(_._2).distinct.length == 1))
      }
      assert(first.getScalarHandle == 0)
    }
  }

  test("non-positive capacity disables retention") {
    for (size <- Seq(0, -1)) {
      TestUtils.withGpuSparkSession(conf(size)) { _ =>
        assert(lookup(1, IntegerType).getScalarHandle == 0)
      }
    }
  }

  test("eviction drops only the cache reference to the least recently used scalar") {
    TestUtils.withGpuSparkSession(conf(4)) { _ =>
      def get(i: Int): Scalar = lookup(i, IntegerType)
      val first = get(1)
      val evicted = withResource(GpuScalar.from(2, IntegerType)) { held =>
        assert(get(2) eq held)
        get(3)
        get(4)
        assert(get(1) eq first)
        assert(held.getScalarHandle != 0)
        get(5)
        assert(get(1) eq first)
        assert(get(2) ne held)
        assert(held.getInt == 2)
        held
      }
      assert(evicted.getScalarHandle == 0)
    }
  }

  test("retry and split retry release projection references") {
    TestUtils.withGpuSparkSession(conf(4)) { _ =>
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
}
