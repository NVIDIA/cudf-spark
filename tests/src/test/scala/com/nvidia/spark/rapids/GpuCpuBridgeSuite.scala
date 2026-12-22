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

import java.io.ObjectInputStream
import java.util.concurrent.{ConcurrentLinkedQueue, TimeUnit}

import ai.rapids.cudf.{ColumnVector, Scalar}
import com.nvidia.spark.rapids.Arm.withResource

import org.apache.spark.{SparkConf, SparkException}
import org.apache.spark.serializer.JavaSerializer
import org.apache.spark.sql.api.java.UDF1
import org.apache.spark.sql.catalyst.expressions.{Abs, Add, Attribute, AttributeReference,
  BoundReference, Literal, NamedExpression, ScalaUDF}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.functions.{col, sum, udf}
import org.apache.spark.sql.types.{DataTypes, IntegerType, LongType}
import org.apache.spark.sql.vectorized.ColumnarBatch

private class ReadObjectDoublingJavaUDF(private var k: Int) extends UDF1[Integer, Integer] {
  private def readObject(in: ObjectInputStream): Unit = {
    in.defaultReadObject()
    k = k * 2
  }

  override def call(x: Integer): Integer = {
    if (x == null) null else k * x + 1
  }
}

private class NonSerializableJavaUDF1(k: Int) extends UDF1[Integer, Integer] {
  // Forces NotSerializableException if anything attempts to re-serialize the resolved runtime UDF.
  private val nonSerializable = new Object()

  override def call(x: Integer): Integer = {
    if (nonSerializable == null || x == null) null else k * x + 1
  }
}

private class ReadResolveNonSerializableJavaUDF(k: Int) extends UDF1[Integer, Integer] {
  private def readResolve(): AnyRef = new NonSerializableJavaUDF1(k * 2)

  override def call(x: Integer): Integer = {
    if (x == null) null else k * x + 1
  }
}

private class ReadObjectDoublingScalaUDF(private var k: Int) extends (Any => Any)
    with Serializable {
  private def readObject(in: ObjectInputStream): Unit = {
    in.defaultReadObject()
    k = k * 2
  }

  override def apply(x: Any): Any = x.asInstanceOf[Int] * k + 1
}

private class ReadObjectDoublingBinaryScalaUDF(
    private var factor: Int,
    argWeight: Int) extends ((Any, Any) => Any) with Serializable {
  private def readObject(in: ObjectInputStream): Unit = {
    in.defaultReadObject()
    factor = factor * 2
  }

  override def apply(x: Any, y: Any): Any =
    x.asInstanceOf[Int] * factor + y.asInstanceOf[Int] * argWeight
}

private object ParallelWorkerClassLoaderTracker {
  val readObjectObservations = new ConcurrentLinkedQueue[(Thread, ClassLoader)]()
  val applyObservations = new ConcurrentLinkedQueue[(Thread, ClassLoader)]()
  @volatile var mutateInReadObject: ClassLoader = null
  @volatile var mutateInApply: ClassLoader = null

  def clear(): Unit = {
    readObjectObservations.clear()
    applyObservations.clear()
    mutateInReadObject = null
    mutateInApply = null
  }
}

private class ParallelWorkerClassLoaderTrackingUDF(
    shouldThrow: Boolean) extends (Any => Any) with Serializable {
  @transient private var recordedApply: Boolean = false

  private def readObject(in: ObjectInputStream): Unit = {
    in.defaultReadObject()
    val thread = Thread.currentThread()
    ParallelWorkerClassLoaderTracker.readObjectObservations.add(
      (thread, thread.getContextClassLoader))
    val mutated = ParallelWorkerClassLoaderTracker.mutateInReadObject
    if (mutated != null) {
      thread.setContextClassLoader(mutated)
    }
  }

  override def apply(x: Any): Any = {
    val thread = Thread.currentThread()
    if (!recordedApply) {
      recordedApply = true
      ParallelWorkerClassLoaderTracker.applyObservations.add(
        (thread, thread.getContextClassLoader))
    }
    val mutated = ParallelWorkerClassLoaderTracker.mutateInApply
    if (mutated != null) {
      thread.setContextClassLoader(mutated)
    }
    if (shouldThrow) {
      throw new IllegalStateException("expected parallel udf failure")
    }
    x.asInstanceOf[Int] + 1
  }
}

/**
 * Unit tests for the CPU Bridge expression functionality.
 * 
 * Tests cover:
 * - Bridge expression structure and properties
 * - Configuration enabling/disabling
 * - Bridge compatibility checking
 */
class GpuCpuBridgeSuite extends SparkQueryCompareTestSuite {

  // ============================================================================
  // Bridge Expression Structure Tests
  // ============================================================================
  
  test("GpuCpuBridgeExpression properties") {
    val cpuExpression = Add(
      BoundReference(0, LongType, nullable = false),
      Literal(100L)
    )
    
    val gpuInput = GpuBoundReference(0, LongType, nullable = false)(
      NamedExpression.newExprId, "x")
    val bridgeExpr = GpuCpuBridgeExpression(
      gpuInputs = Seq(gpuInput),
      cpuExpression = cpuExpression,
      outputDataType = LongType,
      outputNullable = false
    )
    
    assert(bridgeExpr.dataType == LongType)
    assert(!bridgeExpr.nullable)
    assert(bridgeExpr.prettyName == "gpu_cpu_bridge")
    assert(bridgeExpr.hasSideEffects) // Bridge always reports hasSideEffects
    assert(bridgeExpr.children.size == 2) // gpuInput + cpuExpression
    val bridgeSql = bridgeExpr.sql
    assert(bridgeSql.startsWith("gpu_cpu_bridge("))
    assert(bridgeSql.contains("gpuInputs=["))
    assert(bridgeSql.contains("cpuExpression="))
  }
  
  test("GpuCpuBridgeExpression with nullable output") {
    val cpuExpression = Add(
      BoundReference(0, IntegerType, nullable = true),
      Literal(10)
    )
    
    val gpuInput = GpuBoundReference(0, IntegerType, nullable = true)(null, "a")
    val bridgeExpr = GpuCpuBridgeExpression(
      gpuInputs = Seq(gpuInput),
      cpuExpression = cpuExpression,
      outputDataType = IntegerType,
      outputNullable = true
    )
    
    assert(bridgeExpr.dataType == IntegerType)
    assert(bridgeExpr.nullable)
    assert(bridgeExpr.gpuInputs.size == 1)
    assert(bridgeExpr.cpuExpression == cpuExpression)
  }
  
  test("GpuCpuBridgeExpression with multiple GPU inputs") {
    // CPU expression: input0 + input1
    val cpuExpression = Add(
      BoundReference(0, IntegerType, nullable = true),
      BoundReference(1, IntegerType, nullable = true)
    )
    
    val gpuInput0 = GpuBoundReference(0, IntegerType, nullable = true)(null, "a")
    val gpuInput1 = GpuBoundReference(1, IntegerType, nullable = true)(null, "b")
    val bridgeExpr = GpuCpuBridgeExpression(
      gpuInputs = Seq(gpuInput0, gpuInput1),
      cpuExpression = cpuExpression,
      outputDataType = IntegerType,
      outputNullable = true
    )
    
    assert(bridgeExpr.gpuInputs.size == 2)
    assert(bridgeExpr.children.size == 3) // 2 gpuInputs + 1 cpuExpression
  }
  
  test("GpuCpuBridgeExpression prettyName method") {
    val cpuExpression = Add(
      BoundReference(0, IntegerType, nullable = true),
      Literal(5)
    )
    
    val gpuInput = GpuBoundReference(0, IntegerType, nullable = true)(null, "x")
    val bridgeExpr = GpuCpuBridgeExpression(
      gpuInputs = Seq(gpuInput),
      cpuExpression = cpuExpression,
      outputDataType = IntegerType,
      outputNullable = true
    )
    
    assert(bridgeExpr.prettyName == "gpu_cpu_bridge")
  }

  test("CPU bridge worker binds and restores the task context classloader") {
    val thread = Thread.currentThread()
    val originalClassLoader = thread.getContextClassLoader
    val staleWorkerClassLoader = new ClassLoader(originalClassLoader) {}
    val taskClassLoader = new ClassLoader(originalClassLoader) {}
    val mutatedClassLoader = new ClassLoader(originalClassLoader) {}

    try {
      thread.setContextClassLoader(staleWorkerClassLoader)
      GpuCpuBridgeExpression.withThreadContextClassLoader(taskClassLoader) {
        assert(thread.getContextClassLoader eq taskClassLoader)
      }
      assert(thread.getContextClassLoader eq staleWorkerClassLoader)

      intercept[IllegalStateException] {
        GpuCpuBridgeExpression.withThreadContextClassLoader(taskClassLoader) {
          assert(thread.getContextClassLoader eq taskClassLoader)
          throw new IllegalStateException("expected")
        }
      }
      assert(thread.getContextClassLoader eq staleWorkerClassLoader)

      // When previousClassLoader eq classLoader, TCCL mutations inside the body must still be
      // undone in finally on both normal completion and failure.
      thread.setContextClassLoader(taskClassLoader)
      GpuCpuBridgeExpression.withThreadContextClassLoader(taskClassLoader) {
        thread.setContextClassLoader(mutatedClassLoader)
      }
      assert(thread.getContextClassLoader eq taskClassLoader)

      intercept[IllegalStateException] {
        GpuCpuBridgeExpression.withThreadContextClassLoader(taskClassLoader) {
          thread.setContextClassLoader(mutatedClassLoader)
          throw new IllegalStateException("expected")
        }
      }
      assert(thread.getContextClassLoader eq taskClassLoader)

      // Even with a null target classLoader, mutations inside the body must be restored.
      GpuCpuBridgeExpression.withThreadContextClassLoader(null) {
        assert(thread.getContextClassLoader eq taskClassLoader)
        thread.setContextClassLoader(mutatedClassLoader)
      }
      assert(thread.getContextClassLoader eq taskClassLoader)
    } finally {
      thread.setContextClassLoader(originalClassLoader)
    }
  }

  test("Bridge allow-list error reports allowed and disallowed CPU expressions") {
    val cpuExpression = Add(
      Abs(BoundReference(0, IntegerType, nullable = true)),
      Literal(1))
    val bridgeExpr = GpuCpuBridgeExpression(
      gpuInputs = Seq(GpuBoundReference(0, IntegerType, nullable = true)(
        NamedExpression.newExprId, "x")),
      cpuExpression = cpuExpression,
      outputDataType = IntegerType,
      outputNullable = true)
    val conf = new RapidsConf(Map(RapidsConf.TEST_ALLOWED_NONGPU.key -> "Add"))

    val error = intercept[IllegalArgumentException] {
      new GpuTransitionOverrides().assertBridgeExpressionsAllowed(bridgeExpr, conf)
    }

    assert(error.getMessage.contains("DISALLOWED EXPRESSIONS"))
    assert(error.getMessage.contains("(Abs) [NOT ALLOWED]"))
    assert(error.getMessage.contains("ALLOWED EXPRESSIONS (for context)"))
    assert(error.getMessage.contains("(Add) [ALLOWED]"))
  }

  test("GPU assertion rejects an unapproved CPU expression") {
    val error = intercept[IllegalArgumentException] {
      new GpuTransitionOverrides().assertIsOnTheGpu(
        Abs(Literal(1)), new RapidsConf(Map.empty[String, String]))
    }

    assert(error.getMessage.contains("Abs"))
    assert(error.getMessage.contains("is not columnar"))
  }
  
  // ============================================================================
  // Configuration Tests
  // ============================================================================
  
  test("Bridge disallow list config") {
    val conf = new RapidsConf(Map(
      RapidsConf.BRIDGE_DISALLOW_LIST.key -> "org.example.Expr1, org.example.Expr2"
    ))
    
    val disallowList = conf.bridgeDisallowList
    assert(disallowList.contains("org.example.Expr1"))
    assert(disallowList.contains("org.example.Expr2"))
    assert(disallowList.size == 2)
  }
  
  test("Empty bridge disallow list config") {
    val conf = new RapidsConf(Map(
      RapidsConf.BRIDGE_DISALLOW_LIST.key -> ""
    ))
    
    assert(conf.bridgeDisallowList.isEmpty)
  }
  
  test("Bridge disallow list with whitespace") {
    val conf = new RapidsConf(Map(
      RapidsConf.BRIDGE_DISALLOW_LIST.key -> "  org.example.Expr1 ,  org.example.Expr2  "
    ))
    
    val disallowList = conf.bridgeDisallowList
    assert(disallowList.contains("org.example.Expr1"))
    assert(disallowList.contains("org.example.Expr2"))
    assert(disallowList.size == 2)
  }
  
  test("Bridge default config is enabled") {
    // With no config set, bridge should be enabled by default (feature is complete)
    val conf = new RapidsConf(Map.empty[String, String])
    assert(conf.isCpuBridgeEnabled)
  }

  // ============================================================================
  // ScalaUDF Serialization Tests
  // ============================================================================

  private def assertPlanHasCpuBridge(plan: SparkPlan): Unit = {
    val hasBridge = plan.exists { node =>
      node.expressions.exists(_.exists(_.isInstanceOf[GpuCpuBridgeExpression]))
    }
    assert(hasBridge, s"Expected GpuCpuBridgeExpression in plan:\n$plan")
  }

  private def cpuBridgeUdfConf(extra: (String, String)*): SparkConf = {
    val conf = new SparkConf()
      .set(RapidsConf.ENABLE_CPU_BRIDGE.key, "true")
      .set(RapidsConf.ENABLE_CPU_BASED_UDF.key, "false")
    extra.foreach { case (k, v) => conf.set(k, v) }
    conf
  }

  testSparkResultsAreEqualWithCapture(
    "CPU bridge does not double-deserialize non-idempotent Java UDF (sequential)",
    spark => spark.range(0, 1000, 1, 4).selectExpr("cast(id % 100 + 1 as int) AS x"),
    conf = cpuBridgeUdfConf(),
    repart = 4,
    execsAllowedNonGpu = Seq("ScalaUDF")
  ) { df =>
    // k=10 on driver -> k=20 after single task deserialization: doubling(1) = 21.
    df.sparkSession.udf.register(
      "doubling_seq", new ReadObjectDoublingJavaUDF(10), DataTypes.IntegerType)
    df.selectExpr("x", "doubling_seq(1) AS d1", "doubling_seq(x) AS dx")
      .selectExpr("min(d1) AS min_d1", "count_if(dx <> 20 * x + 1) AS wrong_rows",
        "count(*) AS total")
  } { (_, gpuPlan) =>
    assertPlanHasCpuBridge(gpuPlan)
  }

  testSparkResultsAreEqualWithCapture(
    "CPU bridge does not double-deserialize non-idempotent Java UDF (parallel)",
    spark => spark.range(0, 500001, 1, 1).selectExpr("cast(id % 1000 + 1 as int) AS x"),
    conf = cpuBridgeUdfConf(RapidsConf.GPU_BATCH_SIZE_BYTES.key -> "268435456"),
    execsAllowedNonGpu = Seq("ScalaUDF")
  ) { df =>
    df.sparkSession.udf.register(
      "doubling_par", new ReadObjectDoublingJavaUDF(10), DataTypes.IntegerType)
    df.selectExpr("x", "doubling_par(1) AS d1", "doubling_par(x) AS dx")
      .selectExpr("min(d1) AS min_d1", "count_if(dx <> 20 * x + 1) AS wrong_rows",
        "count(*) AS total")
  } { (_, gpuPlan) =>
    assertPlanHasCpuBridge(gpuPlan)
  }

  testSparkResultsAreEqualWithCapture(
    "CPU bridge supports UDF with readResolve returning non-serializable object",
    spark => spark.range(0, 1000, 1, 4).selectExpr("cast(id % 100 + 1 as int) AS x"),
    conf = cpuBridgeUdfConf(),
    execsAllowedNonGpu = Seq("ScalaUDF")
  ) { df =>
    df.sparkSession.udf.register(
      "read_resolve_udf", new ReadResolveNonSerializableJavaUDF(10), DataTypes.IntegerType)
    df.selectExpr("x", "read_resolve_udf(1) AS d1", "read_resolve_udf(x) AS dx")
      .selectExpr("min(d1) AS min_d1", "count_if(dx <> 20 * x + 1) AS wrong_rows")
  } { (_, gpuPlan) =>
    assertPlanHasCpuBridge(gpuPlan)
  }

  testSparkResultsAreEqualWithCapture(
    "CPU bridge handles nested and multiple non-idempotent UDFs in one expression",
    spark => spark.range(0, 1000, 1, 4).selectExpr("cast(id % 50 + 1 as int) AS x"),
    conf = cpuBridgeUdfConf(),
    execsAllowedNonGpu = Seq("ScalaUDF", "Add")
  ) { df =>
    df.sparkSession.udf.register(
      "doubling_nested", new ReadObjectDoublingJavaUDF(10), DataTypes.IntegerType)
    df.selectExpr(
      "doubling_nested(doubling_nested(x)) + doubling_nested(x) AS combined")
  } { (_, gpuPlan) =>
    assertPlanHasCpuBridge(gpuPlan)
  }

  testSparkResultsAreEqualWithCapture(
    "CPU bridge preserves serialized UDF state through aggregate common expressions",
    spark => spark.range(0, 1000, 1, 4).selectExpr("cast(id % 100 + 1 as int) AS x"),
    conf = cpuBridgeUdfConf(),
    execsAllowedNonGpu = Seq("ScalaUDF", "Add")
  ) { df =>
    df.sparkSession.udf.register(
      "doubling_agg", new ReadObjectDoublingJavaUDF(10), DataTypes.IntegerType)
    df.selectExpr(
      "sum(doubling_agg(x + 1)) AS udf_sum",
      "sum(x + 1) AS plain_sum")
  } { (_, gpuPlan) =>
    assertPlanHasCpuBridge(gpuPlan)
  }

  testSparkResultsAreEqualWithCapture(
    "CPU bridge distinguishes anonymous UDFs over the same aggregate input",
    spark => spark.range(0, 1000, 1, 4).selectExpr("cast(id % 100 + 1 as int) AS x"),
    conf = cpuBridgeUdfConf(),
    execsAllowedNonGpu = Seq("ScalaUDF", "KnownNotNull")
  ) { df =>
    val plusOne = udf((x: Int) => x + 1)
    val plusHundred = udf((x: Int) => x + 100)
    df.agg(
      sum(plusOne(col("x"))).as("plus_one_sum"),
      sum(plusHundred(col("x"))).as("plus_hundred_sum"))
  } { (_, gpuPlan) =>
    assertPlanHasCpuBridge(gpuPlan)
  }

  test("GpuCpuBridgeExpression re-serialization preserves original driver UDF bytes") {
    val udf = ScalaUDF(
      new ReadObjectDoublingScalaUDF(10),
      IntegerType,
      Seq(BoundReference(0, IntegerType, nullable = false)),
      udfName = Some("doubling_scala"))
    val gpuInput = GpuBoundReference(0, IntegerType, nullable = false)(
      NamedExpression.newExprId, "x")
    val bridgeExpr = GpuCpuBridgeExpression(Seq(gpuInput), udf, IntegerType, outputNullable = true)

    val serializer = new JavaSerializer(new SparkConf()).newInstance()
    val firstDeser = serializer.deserialize[GpuCpuBridgeExpression](
      serializer.serialize(bridgeExpr))
    val secondDeser = serializer.deserialize[GpuCpuBridgeExpression](
      serializer.serialize(firstDeser))

    assert(secondDeser.toString.contains("doubling_scala"))
    assert(secondDeser.sql.contains("doubling_scala"))

    withResource(ColumnVector.fromInts(1, 2, 3)) { cv =>
      val inputCol = GpuColumnVector.from(cv.incRefCount(), IntegerType)
      withResource(new ColumnarBatch(Array(inputCol), 3)) { batch =>
        withResource(secondDeser.columnarEval(batch)) { result =>
          withResource(result.copyToHost()) { hostResult =>
            // k=10 doubled once on deserialization -> k=20: 20*x + 1 = [21, 41, 61]
            assert(hostResult.getInt(0) == 21)
            assert(hostResult.getInt(1) == 41)
            assert(hostResult.getInt(2) == 61)
          }
        }
      }
    }
  }

  test("serialized UDF state survives tree rewrites and participates in equality") {
    val sharedGpuInput = GpuBoundReference(0, IntegerType, nullable = false)(
      NamedExpression.newExprId, "x")

    def bridge(k: Int): GpuCpuBridgeExpression = {
      val udf = ScalaUDF(
        new ReadObjectDoublingScalaUDF(k),
        IntegerType,
        Seq(BoundReference(0, IntegerType, nullable = false)))
      GpuCpuBridgeExpression(Seq(sharedGpuInput), udf, IntegerType, outputNullable = true)
    }

    val serializer = new JavaSerializer(new SparkConf()).newInstance()
    def roundTrip(expr: GpuCpuBridgeExpression): GpuCpuBridgeExpression =
      serializer.deserialize[GpuCpuBridgeExpression](serializer.serialize(expr))

    val first = roundTrip(bridge(10))
    val sameBytes = roundTrip(first)
    val differentUdf = roundTrip(bridge(100))

    assert(first == sameBytes)
    assert(first.hashCode() == sameBytes.hashCode())
    assert(first.semanticEquals(sameBytes))
    assert(first.gpuInputs == differentUdf.gpuInputs)
    assert(first.cpuExpression == differentUdf.cpuExpression)
    assert(first != differentUdf)
    assert(!first.semanticEquals(differentUdf))

    val replacementInput = GpuBoundReference(0, IntegerType, nullable = true)(
      NamedExpression.newExprId, "rewritten_x")
    val rewritten = first.mapChildren {
      case _: GpuBoundReference => replacementInput
      case child => child
    }.asInstanceOf[GpuCpuBridgeExpression]
    assert(rewritten ne first)
    val canonicalized = first.canonicalized.asInstanceOf[GpuCpuBridgeExpression]

    Seq(rewritten, canonicalized).foreach { expr =>
      withResource(ColumnVector.fromInts(1, 2, 3)) { cv =>
        val inputCol = GpuColumnVector.from(cv.incRefCount(), IntegerType)
        withResource(new ColumnarBatch(Array(inputCol), 3)) { batch =>
          withResource(expr.columnarEval(batch)) { result =>
            withResource(result.copyToHost()) { hostResult =>
              assert(hostResult.getInt(0) == 21)
              assert(hostResult.getInt(1) == 41)
              assert(hostResult.getInt(2) == 61)
            }
          }
        }
      }
    }
  }

  private def snapshotBridgeWorkerClassLoaders(): Map[Thread, ClassLoader] = {
    val result = scala.collection.mutable.Map[Thread, ClassLoader]()
    val iter = Thread.getAllStackTraces.keySet().iterator()
    while (iter.hasNext) {
      val thread = iter.next()
      if (thread.getName.startsWith("gpu-cpu-bridge-worker-")) {
        result(thread) = thread.getContextClassLoader
      }
    }
    result.toMap
  }

  private def drainQueue[T](queue: ConcurrentLinkedQueue[T]): Seq[T] = {
    val items = scala.collection.mutable.ArrayBuffer[T]()
    var next = queue.poll()
    while (next != null) {
      items += next
      next = queue.poll()
    }
    items.toSeq
  }

  test("parallel CPU bridge workers bind and restore the task context classloader") {
    withGpuSparkSession(_ => {
      val numRows = 500001
      assert(GpuCpuBridgeThreadPool.shouldParallelize(numRows))
      val expectedSubBatches = GpuCpuBridgeThreadPool.getSubBatchCount(numRows)
      assert(expectedSubBatches >= 2)

      val callingThread = Thread.currentThread()
      val originalClassLoader = callingThread.getContextClassLoader
      // Prestart core workers while the calling thread still has its original TCCL so every
      // worker thread's prior TCCL is known and distinct from taskClassLoader.
      val pool = GpuCpuBridgeThreadPool.getThreadPool
      pool.prestartAllCoreThreads()
      val initialWorkerClassLoaders = snapshotBridgeWorkerClassLoaders()
      assert(initialWorkerClassLoaders.nonEmpty)

      val taskClassLoader = new ClassLoader(originalClassLoader) {}
      val mutatedInReadObjectClassLoader = new ClassLoader(originalClassLoader) {}
      val mutatedInApplyClassLoader = new ClassLoader(originalClassLoader) {}
      assert(initialWorkerClassLoaders.values.forall(_ ne taskClassLoader))

      val serializer = new JavaSerializer(new SparkConf()).newInstance()
      def makeDeserializedBridge(shouldThrow: Boolean): GpuCpuBridgeExpression = {
        val gpuInput = GpuBoundReference(0, IntegerType, nullable = false)(
          NamedExpression.newExprId, "x")
        val udfExpr = ScalaUDF(
          new ParallelWorkerClassLoaderTrackingUDF(shouldThrow),
          IntegerType,
          Seq(BoundReference(0, IntegerType, nullable = false)))
        val bridge = GpuCpuBridgeExpression(
          Seq(gpuInput), udfExpr, IntegerType, outputNullable = true)
        serializer.deserialize[GpuCpuBridgeExpression](serializer.serialize(bridge))
      }

      def awaitPoolIdle(): Unit = {
        val deadlineNs = System.nanoTime() + TimeUnit.SECONDS.toNanos(10)
        while ((pool.getActiveCount > 0 || pool.getCompletedTaskCount < pool.getTaskCount) &&
            System.nanoTime() < deadlineNs) {
          Thread.sleep(5)
        }
        assert(pool.getActiveCount == 0 && pool.getCompletedTaskCount == pool.getTaskCount,
          s"CPU bridge thread pool did not become idle (active=${pool.getActiveCount}, " +
            s"completed=${pool.getCompletedTaskCount}, total=${pool.getTaskCount})")
      }

      def assertWorkerObservations(
          expectedSeenLoader: ClassLoader,
          expectAllSubBatches: Boolean): Seq[Thread] = {
        // On multi-sub-batch failure, cleanupFuturesOnFailure calls Future.cancel(false), which
        // can return before a sibling worker exits its call()/finally block. Wait for all workers
        // to become idle before checking their restored TCCLs.
        awaitPoolIdle()
        val readObs = drainQueue(ParallelWorkerClassLoaderTracker.readObjectObservations)
        val applyObs = drainQueue(ParallelWorkerClassLoaderTracker.applyObservations)
        if (expectAllSubBatches) {
          assert(readObs.size == expectedSubBatches)
          assert(applyObs.size == expectedSubBatches)
        } else {
          assert(readObs.nonEmpty)
          assert(applyObs.nonEmpty)
        }
        val observedThreads = (readObs ++ applyObs).map { case (workerThread, seenLoader) =>
          assert(workerThread ne callingThread)
          assert(workerThread.getName.startsWith("gpu-cpu-bridge-worker-"))
          assert(seenLoader eq expectedSeenLoader)
          assert(initialWorkerClassLoaders.contains(workerThread),
            s"Unexpected worker thread ${workerThread.getName}")
          workerThread
        }
        initialWorkerClassLoaders.foreach { case (workerThread, expectedRestored) =>
          assert(workerThread.getContextClassLoader eq expectedRestored)
        }
        observedThreads
      }

      try {
        withResource(Scalar.fromInt(7)) { scalar =>
          withResource(ColumnVector.fromScalar(scalar, numRows)) { cv =>
            val inputCol = GpuColumnVector.from(cv.incRefCount(), IntegerType)
            withResource(new ColumnarBatch(Array(inputCol), numRows)) { batch =>
              // Case 1: previousClassLoader ne taskClassLoader.
              callingThread.setContextClassLoader(taskClassLoader)

              ParallelWorkerClassLoaderTracker.clear()
              val normalBridge = makeDeserializedBridge(shouldThrow = false)
              withResource(normalBridge.columnarEval(batch)) { result =>
                withResource(result.copyToHost()) { hostResult =>
                  assert(hostResult.getRowCount == numRows)
                  assert(hostResult.getInt(0) == 8)
                  assert(hostResult.getInt(numRows - 1) == 8)
                }
              }
              assertWorkerObservations(taskClassLoader, expectAllSubBatches = true)

              ParallelWorkerClassLoaderTracker.clear()
              val failingBridge = makeDeserializedBridge(shouldThrow = true)
              val error = intercept[SparkException] {
                failingBridge.columnarEval(batch).close()
              }
              assert(error.getCause.isInstanceOf[IllegalStateException])
              assert(error.getCause.getMessage == "expected parallel udf failure")
              assertWorkerObservations(taskClassLoader, expectAllSubBatches = false)

              // Case 2: previousClassLoader eq taskClassLoader, while UDF readObject and apply
              // mutate TCCL without restoring it.
              var exercisedSameLoaderNormal = false
              var exercisedSameLoaderFailing = false
              initialWorkerClassLoaders.values.toSeq.distinct.foreach { workerClassLoader =>
                callingThread.setContextClassLoader(workerClassLoader)

                ParallelWorkerClassLoaderTracker.clear()
                val mutatingNormalBridge = makeDeserializedBridge(shouldThrow = false)
                ParallelWorkerClassLoaderTracker.mutateInReadObject =
                  mutatedInReadObjectClassLoader
                ParallelWorkerClassLoaderTracker.mutateInApply = mutatedInApplyClassLoader
                withResource(mutatingNormalBridge.columnarEval(batch)) { result =>
                  withResource(result.copyToHost()) { hostResult =>
                    assert(hostResult.getRowCount == numRows)
                    assert(hostResult.getInt(0) == 8)
                    assert(hostResult.getInt(numRows - 1) == 8)
                  }
                }
                val normalWorkers =
                  assertWorkerObservations(workerClassLoader, expectAllSubBatches = true)
                if (normalWorkers.exists(t => initialWorkerClassLoaders(t) eq workerClassLoader)) {
                  exercisedSameLoaderNormal = true
                }

                ParallelWorkerClassLoaderTracker.clear()
                val mutatingFailingBridge = makeDeserializedBridge(shouldThrow = true)
                ParallelWorkerClassLoaderTracker.mutateInReadObject =
                  mutatedInReadObjectClassLoader
                ParallelWorkerClassLoaderTracker.mutateInApply = mutatedInApplyClassLoader
                val mutatingError = intercept[SparkException] {
                  mutatingFailingBridge.columnarEval(batch).close()
                }
                assert(mutatingError.getCause.isInstanceOf[IllegalStateException])
                assert(mutatingError.getCause.getMessage == "expected parallel udf failure")
                val failingWorkers =
                  assertWorkerObservations(workerClassLoader, expectAllSubBatches = false)
                if (failingWorkers.exists(t => initialWorkerClassLoaders(t) eq workerClassLoader)) {
                  exercisedSameLoaderFailing = true
                }
              }
              assert(exercisedSameLoaderNormal)
              assert(exercisedSameLoaderFailing)
            }
          }
        }
      } finally {
        ParallelWorkerClassLoaderTracker.clear()
        callingThread.setContextClassLoader(originalClassLoader)
      }
    })
  }

  test("bind preserves serialized UDF state without sharing mutable metrics across copies") {
    val inputAttr = AttributeReference("x", IntegerType, nullable = false)()
    val udfExpr = ScalaUDF(
      new ReadObjectDoublingScalaUDF(10),
      IntegerType,
      Seq(BoundReference(0, IntegerType, nullable = false)))
    val driverBridge = GpuCpuBridgeExpression(
      Seq(inputAttr), udfExpr, IntegerType, outputNullable = true)

    val serializer = new JavaSerializer(new SparkConf()).newInstance()
    def roundTrip(expr: GpuCpuBridgeExpression): GpuCpuBridgeExpression =
      serializer.deserialize[GpuCpuBridgeExpression](serializer.serialize(expr))

    val unbound = roundTrip(driverBridge)
    val bound = unbound.bind(Seq(inputAttr)).asInstanceOf[GpuCpuBridgeExpression]
    val procMetric = new LocalGpuMetric
    val waitMetric = new LocalGpuMetric
    bound.injectMetrics(Map(
      GpuMetric.CPU_BRIDGE_PROCESSING_TIME -> procMetric,
      GpuMetric.CPU_BRIDGE_WAIT_TIME -> waitMetric))

    val noMetricsBound = unbound.bind(Seq(inputAttr)).asInstanceOf[GpuCpuBridgeExpression]
    val canonicalizedUnbound = unbound.canonicalized.asInstanceOf[GpuCpuBridgeExpression]
    val canonicalizedNoMetrics = noMetricsBound.canonicalized.asInstanceOf[GpuCpuBridgeExpression]
    val rewrittenBound = bound.mapChildren {
      case ref: GpuBoundReference =>
        GpuBoundReference(ref.ordinal, ref.dataType, !ref.nullable)(
          NamedExpression.newExprId, "rewritten_x")
      case child => child
    }.asInstanceOf[GpuCpuBridgeExpression]
    assert(rewrittenBound ne bound)
    val reserializedBound = roundTrip(bound)

    assert(unbound.processingTimeMetric.isEmpty)
    assert(unbound.waitTimeMetric.isEmpty)
    assert(noMetricsBound.processingTimeMetric.isEmpty)
    assert(noMetricsBound.waitTimeMetric.isEmpty)
    assert(canonicalizedUnbound.processingTimeMetric.isEmpty)
    assert(canonicalizedUnbound.waitTimeMetric.isEmpty)
    assert(canonicalizedNoMetrics.processingTimeMetric.isEmpty)
    assert(canonicalizedNoMetrics.waitTimeMetric.isEmpty)
    assert(rewrittenBound.processingTimeMetric.contains(procMetric))
    assert(rewrittenBound.waitTimeMetric.contains(waitMetric))
    assert(reserializedBound.processingTimeMetric.isDefined)
    assert(reserializedBound.waitTimeMetric.isDefined)

    def evalAndAssert(expr: GpuCpuBridgeExpression): Unit = {
      withResource(ColumnVector.fromInts(1, 2, 3)) { cv =>
        val inputCol = GpuColumnVector.from(cv.incRefCount(), IntegerType)
        withResource(new ColumnarBatch(Array(inputCol), 3)) { batch =>
          withResource(expr.columnarEval(batch)) { result =>
            withResource(result.copyToHost()) { hostResult =>
              assert(hostResult.getInt(0) == 21)
              assert(hostResult.getInt(1) == 41)
              assert(hostResult.getInt(2) == 61)
            }
          }
        }
      }
    }

    evalAndAssert(bound)
    assert(procMetric.value > 0L)
    assert(waitMetric.value > 0L)

    procMetric.set(0L)
    waitMetric.set(0L)
    evalAndAssert(noMetricsBound)
    evalAndAssert(canonicalizedNoMetrics)
    val boundFromCanonicalized = canonicalizedUnbound
      .bind(Seq(inputAttr.canonicalized.asInstanceOf[Attribute]))
      .asInstanceOf[GpuCpuBridgeExpression]
    evalAndAssert(boundFromCanonicalized)
    assert(procMetric.value == 0L)
    assert(waitMetric.value == 0L)

    evalAndAssert(rewrittenBound)
    assert(procMetric.value > 0L)
    assert(waitMetric.value > 0L)

    // Clearing metrics on a rewritten copy must not affect the original bound expression.
    rewrittenBound.injectMetrics(Map.empty)
    procMetric.set(0L)
    waitMetric.set(0L)
    evalAndAssert(rewrittenBound)
    assert(procMetric.value == 0L)
    assert(waitMetric.value == 0L)

    evalAndAssert(bound)
    assert(procMetric.value > 0L)
    assert(waitMetric.value > 0L)

    evalAndAssert(reserializedBound)
  }

  test("commutative multi-UDF canonicalization preserves UDF slot bindings and inequality") {
    val sharedGpuInput = GpuBoundReference(0, IntegerType, nullable = false)(
      NamedExpression.newExprId, "x")
    val udfF = new ReadObjectDoublingBinaryScalaUDF(10, 1)   // after 1 deser: 20 * x + y
    val udfG = new ReadObjectDoublingBinaryScalaUDF(100, 10) // after 1 deser: 200 * x + 10 * y

    val serializer = new JavaSerializer(new SparkConf()).newInstance()
    def roundTrip(expr: GpuCpuBridgeExpression): GpuCpuBridgeExpression =
      serializer.deserialize[GpuCpuBridgeExpression](serializer.serialize(expr))

    def makeCommutativeBridge(leftConst: Int, rightConst: Int): GpuCpuBridgeExpression = {
      val leftUdf = ScalaUDF(
        udfF,
        IntegerType,
        Seq(BoundReference(0, IntegerType, nullable = false), Literal(leftConst)))
      val rightUdf = ScalaUDF(
        udfG,
        IntegerType,
        Seq(BoundReference(0, IntegerType, nullable = false), Literal(rightConst)))
      GpuCpuBridgeExpression(
        Seq(sharedGpuInput),
        Add(leftUdf, rightUdf),
        IntegerType,
        outputNullable = true)
    }

    val (leftConst, rightConst, deser) = Seq(
      (1, 2), (2, 1), (1, 10), (10, 1), (3, 7), (7, 3), (11, 29), (29, 11)
    ).view.map { case (l, r) =>
      (l, r, roundTrip(makeCommutativeBridge(l, r)))
    }.find { case (_, _, expr) =>
      val add = expr.cpuExpression.asInstanceOf[Add]
      add.left.canonicalized.hashCode > add.right.canonicalized.hashCode
    }.getOrElse(fail("Could not find literal pair where Add.canonicalized reorders UDF children"))

    val origAdd = deser.cpuExpression.asInstanceOf[Add]
    val canonicalized = deser.canonicalized.asInstanceOf[GpuCpuBridgeExpression]
    val canonAdd = canonicalized.cpuExpression.asInstanceOf[Add]
    assert(canonAdd.left == origAdd.right.canonicalized)
    assert(canonAdd.right == origAdd.left.canonicalized)

    Seq(deser, canonicalized).foreach { expr =>
      withResource(ColumnVector.fromInts(1, 2, 3)) { cv =>
        val inputCol = GpuColumnVector.from(cv.incRefCount(), IntegerType)
        withResource(new ColumnarBatch(Array(inputCol), 3)) { batch =>
          withResource(expr.columnarEval(batch)) { result =>
            withResource(result.copyToHost()) { hostResult =>
              Seq(1, 2, 3).zipWithIndex.foreach { case (x, idx) =>
                val expected = (20 * x + leftConst) + (200 * x + 10 * rightConst)
                assert(hostResult.getInt(idx) == expected)
              }
            }
          }
        }
      }
    }

    val exprAB = roundTrip(makeCommutativeBridge(1, 2))
    val exprBA = roundTrip(makeCommutativeBridge(2, 1))
    assert(exprAB != exprBA)
    assert(exprAB.canonicalized != exprBA.canonicalized)
    assert(!exprAB.semanticEquals(exprBA))
  }
}
