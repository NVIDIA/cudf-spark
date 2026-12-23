/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION.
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

package org.apache.spark.sql.rapids.suites

import java.time.ZoneId
import java.util.TimeZone

import com.nvidia.spark.rapids.{GpuAlias, GpuGetJsonObject, GpuLiteral, GpuProjectExec}
import org.scalactic.source.Position
import org.scalatest.Tag

import org.apache.spark.sql.{DataFrame, JsonFunctionsSuite, Row}
import org.apache.spark.sql.catalyst.expressions.Expression
import org.apache.spark.sql.catalyst.util.DateTimeTestUtils.withDefaultTimeZone
import org.apache.spark.sql.functions.from_json
import org.apache.spark.sql.rapids.utils.{RapidsJsonConfTrait, RapidsSQLTestsTrait, SharedSuite,
  SuiteTestSettings}
import org.apache.spark.sql.types.{ArrayType, LongType, StringType, StructType}

class RapidsJsonFunctionsSuite
    extends JsonFunctionsSuite
    with RapidsSQLTestsTrait
    with RapidsJsonConfTrait
    with RapidsTimeTypeTests
    with SharedSuite {
  override protected def suiteSettings = RapidsJsonFunctionsSuite

  import RapidsJsonFunctionsSuite.{codegen, nullJson, nullPath}
  import testImplicits._

  val originalTimeZone = TimeZone.getDefault

  override def beforeAll(): Unit = {
    super.beforeAll()
    // Set timezone to UTC to avoid fallback, so that tests run on GPU to detect bugs
    TimeZone.setDefault(TimeZone.getTimeZone("UTC"))
  }

  override def afterAll(): Unit = {
    TimeZone.setDefault(originalTimeZone)
    super.afterAll()
  }

  override protected def test(testName: String, testTags: Tag*)(testFun: => Any)(implicit
      pos: Position): Unit = {
    super.test(testName, testTags: _*) {
      testName match {
        case "to_json ISO default - old dates" =>
          // Timestamp.valueOf uses the JVM zone. Match the SQL zone used by this Spark test.
          withDefaultTimeZone(ZoneId.of("America/Los_Angeles")) { testFun }
        case _ => testFun
      }
    }
  }

  private def projectedExpression(df: DataFrame): Expression = {
    val projects = getExecutedPlan(df).collect { case project: GpuProjectExec => project }
    assert(projects.size == 1, s"Expected one GPU project in ${df.queryExecution.executedPlan}")
    projects.head.projectList.last match {
      case alias: GpuAlias => alias.child
      case other => other
    }
  }

  // Only replace the CPU codegen cases registered by this Spark version.
  if (testNames.contains(codegen)) {
    testRapids(codegen) {
      withTempView("GetJsonObjectTable") {
        val data = Seq(("1", """{"f1": "value1", "f5": 5.23}""")).toDF("key", "jstring")
        data.createOrReplaceTempView("GetJsonObjectTable")
        val df = sql("SELECT key, get_json_object(jstring, '$.f1') FROM GetJsonObjectTable")
        checkAnswer(df, Seq(Row("1", "value1")))
        assert(projectedExpression(df).isInstanceOf[GpuGetJsonObject])
      }
    }
  }

  if (testNames.contains(nullPath)) {
    testRapids(nullPath) {
      val data = Seq(("""{"name": "alice", "age": 5}""", "")).toDF("a", "b")
      val df = data.selectExpr("get_json_object(a, null)")
      checkAnswer(df, Row(null))
      assert(projectedExpression(df).isInstanceOf[GpuGetJsonObject])
    }
  }

  if (testNames.contains(nullJson)) {
    testRapids(nullJson) {
      val data = Seq(("""{"name": "alice", "age": 5}""", "")).toDF("a", "b")
      val df = data.selectExpr("get_json_object(null, '$.name')")
      checkAnswer(df, Row(null))
      // Spark folds the null JSON input to a typed null before GPU conversion.
      projectedExpression(df) match {
        case GpuLiteral(null, StringType) =>
        case other => fail(s"Expected a GPU string null, got $other")
      }
    }
  }

  testRapids("SPARK-33134: return partial results for root JSON objects on GPU") {
    val st = new StructType()
      .add("c1", LongType)
      .add("c2", ArrayType(new StructType().add("c3", LongType).add("c4", StringType)))

    val df1 = Seq("""{"c2": [19], "c1": 123456}""").toDF("c0")
    checkAnswer(df1.select(from_json($"c0", st)), Row(Row(123456, null)))

    // Preserve the original Spark 3.3 expectation for a malformed nested struct.
    // With partial results enabled, Spark 3.4.2+ keeps c1. GPU support is tracked in #17369.
    withSQLConf("spark.sql.json.enablePartialResults" -> "false") {
      val df2 = Seq("""{"data": {"c2": [19], "c1": 123456}}""").toDF("c0")
      checkAnswer(
        df2.select(from_json($"c0", new StructType().add("data", st))),
        Row(Row(null)))
    }
  }
}

object RapidsJsonFunctionsSuite
    extends SuiteTestSettings[RapidsJsonFunctionsSuite](strictGpuValidation = false) {
  suite
    .exclude("SPARK-33134: return partial results only for root JSON objects",
      ADJUST_UT("Inherited test also exercises unsupported root ArrayType and " +
        "MapType[String, StructType]. The nested struct uses the Spark 3.3 behavior " +
        "in testRapids. Partial results for nested structs are tracked in #17369."))

  private val codegen = "function get_json_object - Codegen Support"
  private val nullPath = "function get_json_object - path is null"
  private val nullJson = "function get_json_object - json is null"
  private val gpuProjection = ADJUST_UT(
    "Replace the CPU WholeStageCodegenExec check with GPU projection and expression checks " +
      "while retaining the Spark query and expected rows.")
  suite
    .exclude(codegen, gpuProjection)
    .exclude(nullPath, gpuProjection)
    .exclude(nullJson, gpuProjection)
}
