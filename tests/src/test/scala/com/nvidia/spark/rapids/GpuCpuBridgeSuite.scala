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

import ai.rapids.cudf.ColumnVector
import com.nvidia.spark.rapids.Arm.withResource

import org.apache.spark.SparkConf
import org.apache.spark.serializer.JavaSerializer
import org.apache.spark.sql.api.java.UDF1
import org.apache.spark.sql.catalyst.expressions.{Abs, Add, BoundReference, Literal,
  NamedExpression, ScalaUDF}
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

    val replacementInput = GpuBoundReference(0, IntegerType, nullable = false)(
      NamedExpression.newExprId, "rewritten_x")
    val rewritten = first.mapChildren {
      case _: GpuBoundReference => replacementInput
      case child => child
    }.asInstanceOf[GpuCpuBridgeExpression]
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
}
