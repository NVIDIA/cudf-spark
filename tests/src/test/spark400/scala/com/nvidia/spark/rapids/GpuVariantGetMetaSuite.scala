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
{"spark":["400","420"],"carryForward":"all"}
{"spark":["400db173","410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.VariantApiTestFixtures._
import org.apache.commons.io.IOUtils
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.expressions.{BoundReference, Expression, IsNotNull, IsNull,
  Literal}
import org.apache.spark.sql.catalyst.expressions.variant.VariantGet
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types.{ArrayType, DataType, DecimalType, IntegerType, MapType,
  StringType, StructType, TimestampNTZType, TimestampType, VariantType}

class GpuVariantGetMetaSuite extends AnyFunSuite {
  private def loadClass(name: String): Class[_] = Class.forName(name, false,
    Thread.currentThread().getContextClassLoader)

  test("cached status capability uses the expression loader rather than the context loader") {
    val moduleName = "com.nvidia.spark.rapids.GpuVariantGet$"
    val parent = classOf[GpuVariantGet].getClassLoader
    val resource = parent.getResourceAsStream(moduleName.replace('.', '/') + ".class")
    assert(resource != null)
    val definition = withResource(resource)(IOUtils.toByteArray)
    class FreshModuleLoader extends ClassLoader(parent) {
      def defineModule(): Class[_] = defineClass(moduleName, definition, 0, definition.length)
    }
    // A fresh companion avoids inheriting a cached true from a different suite in the same JVM.
    val moduleClass = new FreshModuleLoader().defineModule()
    val thread = Thread.currentThread()
    val original = thread.getContextClassLoader
    try {
      thread.setContextClassLoader(new ClassLoader(null) {})
      val module = moduleClass.getField("MODULE$").get(null)
      Seq("isVariantCudfAvailable", "isVariantDecimalCudfAvailable",
          "isVariantTimestampCudfAvailable", "isVariantMultiFieldCudfAvailable").foreach { probe =>
        withClue(probe) {
          assert(moduleClass.getMethod(probe).invoke(module) == java.lang.Boolean.TRUE)
        }
      }
    } finally {
      thread.setContextClassLoader(original)
    }
  }

  private def fixtureApis(
      utils: Class[_] = classOf[Utils],
      result: Class[_] = classOf[Result],
      status: Class[_] = classOf[Status],
      check: (String => Class[_]) => Boolean = GpuVariantExtraction.hasDecimalApis): Boolean = {
    check {
      case "ai.rapids.cudf.VariantUtils" => utils
      case "ai.rapids.cudf.VariantOperationResult" => result
      case "ai.rapids.cudf.VariantOperationStatus" => status
      case name => throw new ClassNotFoundException(name)
    }
  }

  test("coordinated reflection fixtures satisfy every required API") {
    assert(fixtureApis())
    assert(fixtureApis(check = GpuVariantExtraction.hasRequiredApis))
  }

  // Each rejected fixture differs from the accepted one in one member. Checking the accepted
  // fixtures in the same call shows that the rejection is not a failure to load the fixtures.
  private def assertFixtureRejected(
      utils: Class[_] = classOf[Utils],
      result: Class[_] = classOf[Result],
      status: Class[_] = classOf[Status]): Unit = {
    assert(fixtureApis())
    assert(!fixtureApis(utils, result, status))
    assert(!fixtureApis(utils, result, status, GpuVariantExtraction.hasRequiredApis))
  }

  test("plain cast must be static, accept a value and type, and return ColumnVector") {
    Seq(classOf[StatusCastOnlyUtils], classOf[WrongCastParametersUtils],
      classOf[WrongCastReturnUtils], classOf[NonStaticCastUtils]).foreach { utils =>
      withClue(utils.getSimpleName) { assertFixtureRejected(utils = utils) }
    }
  }

  test("only decimal needs a static status cast that takes the prior status") {
    // A cuDF without a usable status cast keeps every other target on the GPU.
    Seq(classOf[PlainCastUtils], classOf[WrongStatusCastParametersUtils],
      classOf[WrongStatusCastReturnUtils], classOf[NonStaticStatusCastUtils]).foreach { utils =>
      withClue(utils.getSimpleName) {
        assert(fixtureApis())
        assert(!fixtureApis(utils = utils))
        assert(fixtureApis(utils = utils, check = GpuVariantExtraction.hasRequiredApis))
      }
    }
  }

  test("extraction must be static and return the result owner") {
    Seq(classOf[WrongExtractionReturnUtils], classOf[NonStaticExtractionUtils]).foreach { utils =>
      withClue(utils.getSimpleName) { assertFixtureRejected(utils = utils) }
    }
  }

  test("result must implement AutoCloseable even if it declares close") {
    assertFixtureRejected(utils = classOf[NonOwningUtils], result = classOf[NonOwningResult])
    // An AutoCloseable already inherits close():void, so a missing/wrong close return cannot
    // be isolated with a legal Java fixture after the assignability check succeeds.
  }

  test("result value getter must exist and return ColumnVector") {
    Seq((classOf[MissingValueUtils], classOf[MissingValueResult]),
      (classOf[WrongValueUtils], classOf[WrongValueResult])).foreach { case (utils, result) =>
      withClue(result.getSimpleName) { assertFixtureRejected(utils = utils, result = result) }
    }
  }

  test("result status getter must exist and return ColumnVector") {
    Seq((classOf[MissingStatusUtils], classOf[MissingStatusResult]),
      (classOf[WrongStatusUtils], classOf[WrongStatusResult])).foreach { case (utils, result) =>
      withClue(result.getSimpleName) { assertFixtureRejected(utils = utils, result = result) }
    }
  }

  test("status native ID must exist and return primitive int") {
    Seq(classOf[MissingNativeIdStatus], classOf[WrongNativeIdStatus]).foreach { status =>
      withClue(status.getSimpleName) { assertFixtureRejected(status = status) }
    }
  }

  test("each required status field must exist and have the status type") {
    Seq(classOf[MissingVariantNullStatus], classOf[WrongVariantNullStatus],
      classOf[MissingMalformedStatus], classOf[WrongMalformedStatus]).foreach { status =>
      withClue(status.getSimpleName) { assertFixtureRejected(status = status) }
    }
  }

  test("only decimal needs a ROW_NULL status field of the status type") {
    // The decimal decoder reads ROW_NULL; no other target does.
    Seq(classOf[MissingRowNullStatus], classOf[WrongRowNullStatus]).foreach { status =>
      withClue(status.getSimpleName) {
        assert(fixtureApis())
        assert(!fixtureApis(status = status))
        assert(fixtureApis(status = status, check = GpuVariantExtraction.hasRequiredApis))
      }
    }
  }

  test("only combining needs a static extraction that takes a path array and returns results") {
    def multiField(utils: Class[_]): Boolean =
      fixtureApis(utils = utils, check = GpuVariantExtraction.hasMultiFieldApis)
    assert(multiField(classOf[MultiFieldUtils]))
    assert(fixtureApis(utils = classOf[Utils]))
    Seq(classOf[Utils], classOf[WrongMultiFieldReturnUtils],
      classOf[WrongMultiFieldParametersUtils], classOf[NonStaticMultiFieldUtils],
      classOf[MultiFieldWithoutPlainCastUtils]).foreach { utils =>
      withClue(utils.getSimpleName)(assert(!multiField(utils)))
    }
    assert(!GpuVariantExtraction.hasMultiFieldApis(_ => throw new ClassNotFoundException))
    assert(!GpuVariantExtraction.hasMultiFieldApis(_ => throw new NoClassDefFoundError))
    // The cuDF on the test classpath provides it.
    assert(GpuVariantExtraction.hasMultiFieldApis(loadClass))
  }

  test("status extraction capability rejects missing, legacy, and incomplete APIs") {
    assert(GpuVariantExtraction.hasRequiredApis(loadClass))
    assert(!GpuVariantExtraction.hasRequiredApis(_ => throw new ClassNotFoundException))
    assert(!GpuVariantExtraction.hasRequiredApis { name =>
      if (name == "ai.rapids.cudf.VariantUtils") classOf[String] else loadClass(name)
    })
    Seq("ai.rapids.cudf.VariantOperationResult", "ai.rapids.cudf.VariantOperationStatus")
      .foreach { missing =>
        assert(!GpuVariantExtraction.hasRequiredApis { name =>
          if (name == missing) throw new ClassNotFoundException(name) else loadClass(name)
        })
      }
    // This checks the first return-type predicate; the coordinated fixtures above reach the
    // remaining predicates without short-circuiting at that first comparison.
    assert(!GpuVariantExtraction.hasRequiredApis { name =>
      if (name == "ai.rapids.cudf.VariantOperationResult") classOf[AutoCloseable]
      else loadClass(name)
    })
    // A class can exist while one of its binary dependencies cannot be linked.
    assert(!GpuVariantExtraction.hasRequiredApis(_ => throw new NoClassDefFoundError))
  }

  test("timestamp targets also need the Variant logical type APIs") {
    assert(GpuVariantExtraction.hasTimestampApis(loadClass))
    def withFixtures(utils: Class[_])(name: String): Class[_] = name match {
      case "ai.rapids.cudf.VariantUtils" => utils
      case "ai.rapids.cudf.VariantOperationResult" => classOf[Result]
      case "ai.rapids.cudf.VariantOperationStatus" => classOf[Status]
      case other => loadClass(other)
    }
    // Without the decimal APIs, which stand for timestamp decoding: here ROW_NULL is missing,
    // and the real VariantUtils has getVariantTypeId.
    def withStatus(status: Class[_])(name: String): Class[_] =
      if (name == "ai.rapids.cudf.VariantOperationStatus") status else loadClass(name)
    assert(GpuVariantExtraction.hasTimestampApis(withStatus(classOf[Status])))
    assert(!GpuVariantExtraction.hasTimestampApis(withStatus(classOf[MissingRowNullStatus])))
    // With a VariantUtils that has the decimal APIs but lacks getVariantTypeId.
    assert(fixtureApis())
    assert(!GpuVariantExtraction.hasTimestampApis(withFixtures(classOf[Utils])))
    // Without VariantLogicalType.
    assert(!GpuVariantExtraction.hasTimestampApis { name =>
      if (name == "ai.rapids.cudf.VariantLogicalType") throw new ClassNotFoundException(name)
      else loadClass(name)
    })
    assert(!GpuVariantExtraction.hasTimestampApis(_ => throw new NoClassDefFoundError))
  }

  private def assertRejected(
      targetType: DataType,
      strict: Boolean = false,
      bridge: Boolean = true,
      incompatible: Boolean = true): Unit = {
    val expression = VariantGet(BoundReference(0, VariantType, nullable = true),
      Literal("$.id"), targetType, failOnError = strict, timeZoneId = Some("UTC"))
    val conf = new RapidsConf(Map(
      RapidsConf.ENABLE_CPU_BRIDGE.key -> bridge.toString,
      RapidsConf.INCOMPATIBLE_OPS.key -> incompatible.toString))
    val meta = GpuOverrides.wrapExpr(expression, conf, None)
    meta.tagForGpu()
    assert(!meta.canThisBeReplaced)
  }

  test("TIMESTAMP_NTZ targets, strict mode, and disabled gates stay on the CPU") {
    assertRejected(targetType = TimestampNTZType)
    Seq(IntegerType, TimestampType, DecimalType(10, 2), DecimalType(38, 38)).foreach { target =>
      assertRejected(targetType = target, strict = true)
      assertRejected(targetType = target, bridge = false)
      assertRejected(targetType = target, incompatible = false)
    }
  }

  test("decimal target registration preserves precision and scale through GPU conversion") {
    Seq(DecimalType(1, 0), DecimalType(9, 2), DecimalType(10, 1), DecimalType(18, 0),
      DecimalType(19, 18), DecimalType(38, 37), DecimalType(38, 38)).foreach { target =>
      val expression = VariantGet(BoundReference(0, VariantType, nullable = true),
        Literal("$.id"), target, failOnError = false, timeZoneId = Some("UTC"))
      val conf = new RapidsConf(Map(
        RapidsConf.ENABLE_CPU_BRIDGE.key -> "true",
        RapidsConf.INCOMPATIBLE_OPS.key -> "true"))
      val meta = GpuOverrides.wrapExpr(expression, conf, None)
      meta.tagForGpu()
      assert(meta.canThisBeReplaced, s"decimal registration rejected $target")
      val gpu = meta.convertToGpu().asInstanceOf[GpuVariantGet]
      assert(gpu.dataType == target)
      assert(gpu.cpuFallback.targetType == target)
    }
  }

  test("the GPU path has no leading zeros in its indexes and the CPU expression is unchanged") {
    val expression = VariantGet(BoundReference(0, VariantType, nullable = true),
      Literal("$[00].a[010]"), IntegerType, failOnError = false, timeZoneId = Some("UTC"))
    val conf = new RapidsConf(Map(
      RapidsConf.ENABLE_CPU_BRIDGE.key -> "true",
      RapidsConf.INCOMPATIBLE_OPS.key -> "true"))
    val meta = GpuOverrides.wrapExpr(expression, conf, None)
    meta.tagForGpu()
    assert(meta.canThisBeReplaced)
    val gpu = meta.convertToGpu().asInstanceOf[GpuVariantGet]
    assert(gpu.path == "$[0].a[10]")
    assert(gpu.cpuFallback.path == expression.path)
  }

  test("decimal support metadata reports the nonnegative-scale restriction") {
    val rule = GpuOverrides.expressions(classOf[VariantGet])
    val checks = rule.getChecks.get.asInstanceOf[ExprChecks]
    val support = checks.support(TypeEnum.DECIMAL)(ProjectExprContext)("result")
    assert(support.text == "PS")
    support match {
      case partial: PartiallySupported =>
        assert(partial.note.exists(_.contains("nonnegative")))
      case other => fail(s"Expected partial decimal support, got ${other.text}")
    }
    assert(rule.incompatDoc.isDefined)
  }

  test("legacy negative decimal scales fall back during planning") {
    val sqlConf = new SQLConf
    sqlConf.setConfString("spark.sql.legacy.allowNegativeScaleOfDecimal", "true")
    SQLConf.withExistingConf(sqlConf) {
      assertRejected(targetType = DecimalType(10, -2))
    }
  }

  test("try_variant_get to TIMESTAMP runs on the GPU in the session time zone") {
    def plan(zone: String, settings: (String, String)*): GpuVariantGet = {
      val conf = new RapidsConf(Map(
        RapidsConf.ENABLE_CPU_BRIDGE.key -> "true",
        RapidsConf.INCOMPATIBLE_OPS.key -> "true") ++ settings)
      val meta = GpuOverrides.wrapExpr(VariantGet(
        BoundReference(0, VariantType, nullable = true), Literal("$.a"), TimestampType,
        failOnError = false, timeZoneId = Some(zone)), conf, None)
      meta.tagForGpu()
      assert(meta.canThisBeReplaced)
      meta.convertToGpu().asInstanceOf[GpuVariantGet]
    }
    Seq("UTC", "America/Los_Angeles", "+05:30").foreach { zone =>
      withClue(zone) {
        val gpu = plan(zone)
        assert(gpu.dataType == TimestampType && gpu.castStringToTimestamp)
        assert(gpu.cpuFallback.timeZoneId.contains(zone))
      }
    }
    // With the plugin's string to timestamp cast disabled, strings are converted on the CPU, but
    // the expression stays on the GPU for values stored as timestamps.
    assert(!plan("UTC", RapidsConf.ENABLE_CAST_STRING_TO_TIMESTAMP.key -> "false")
      .castStringToTimestamp)
  }

  test("Variant extraction is supported outside UTC") {
    val expression = VariantGet(
      BoundReference(0, VariantType, nullable = true),
      Literal("$.id"),
      IntegerType,
      failOnError = false,
      timeZoneId = Some("Asia/Shanghai"))
    val conf = new RapidsConf(Map(
      RapidsConf.ENABLE_CPU_BRIDGE.key -> "true",
      RapidsConf.INCOMPATIBLE_OPS.key -> "true"))

    val meta = GpuOverrides.wrapExpr(expression, conf, None)
    meta.tagForGpu()

    assert(meta.canThisBeReplaced)
    val gpuExpression = meta.convertToGpu().asInstanceOf[GpuVariantGet]
    assert(gpuExpression.cpuFallback.timeZoneId.contains("Asia/Shanghai"))
  }

  test("null checks on Variant columns run on the GPU but not as AST expressions") {
    val conf = new RapidsConf(Map(RapidsConf.ENABLE_PROJECT_AST.key -> "true"))
    def check(dataType: DataType, canBeAst: Boolean): Unit = {
      val input = BoundReference(0, dataType, nullable = true)
      Seq[Expression](IsNull(input), IsNotNull(input)).foreach { expression =>
        withClue(expression) {
          val meta = GpuOverrides.wrapExpr(expression, conf, None)
          meta.tagForGpu()
          assert(meta.canThisBeReplaced)
          assert(meta.canThisBeAst == canBeAst)
          // Project planning accepts any input column, so the null check itself must be excluded.
          assert(meta.canSelfBeAst == canBeAst)
          val planned = GpuProjectAstPlanner.wrapProjectOutputs(
            Seq(GpuAlias(meta.convertToGpu(), "result")()), SQLConf.get,
            enableAst = true, enableAstJit = true)
          assert(planned.size == 1 &&
            GpuProjectAstExpressionBase.extractTopLevel(planned.head).isDefined == canBeAst)
        }
      }
    }
    check(IntegerType, canBeAst = true)
    Seq(VariantType, new StructType().add("v", VariantType), ArrayType(VariantType),
      MapType(StringType, VariantType)).foreach(check(_, canBeAst = false))
  }
}
