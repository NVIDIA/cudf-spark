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

import org.apache.spark.SparkConf
import org.apache.spark.sql.catalyst.expressions.{AttributeReference, Expression}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.GpuGetStructField
import org.apache.spark.sql.rapids.catalyst.expressions.{GpuEquivalentExpressions, GpuExpressionCombiner}
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims._
import org.apache.spark.sql.types.StringType

/**
 * Array indexes above Int.MaxValue are valid Spark paths and select nothing.
 * The GPU path used to throw while building the JNI instruction.
 *
 * Also covers how get_json_object expressions are combined.
 */
class GetJsonObjectLargeIndexSuite extends SparkQueryCompareTestSuite {

  test("pathForJni drops indexes that do not fit in a JNI int") {
    def prepared(path: String): Option[List[PathInstruction]] =
      GpuGetJsonObject.pathForJni(GpuGetJsonObject.parseJsonPath(path))

    def indexOf(path: String): Option[Long] =
      prepared(path).flatMap(_.collectFirst { case PathInstruction.Index(index) => index })

    assert(indexOf("$[0]").contains(0L))
    assert(indexOf("$[2147483647]").contains(Int.MaxValue.toLong))
    assert(indexOf("$.a[1]").contains(1L))
    assert(prepared("$[2147483648]").isEmpty)
    assert(prepared("$[0000000000000000002147483648]").isEmpty)
    assert(prepared("$[9223372036854775807]").isEmpty)
    assert(prepared("$.a[2147483648]").isEmpty)
    assert(prepared("$.a[0][2147483648]").isEmpty)
    assert(prepared("$[*][2147483648]").isEmpty)
    // Separate wildcards already select nothing. Keep that behavior.
    assert(prepared("$.*").isEmpty)
    assert(prepared("$[not-an-index]").isEmpty)
  }

  test("replaceMultiExpressions keeps in-range paths and drops out-of-range paths") {
    val jsonAttr = AttributeReference("j", StringType)()
    def getJson(path: String): GpuGetJsonObject =
      GpuGetJsonObject(jsonAttr, GpuLiteral(path))(None, 0)

    val conf = new SQLConf()
    conf.setConfString(
      RapidsConf.ENABLE_COMBINED_EXPR_PREFIX + classOf[GpuGetJsonObject].getSimpleName,
      "true")

    def verifyCombinedPaths(
        cases: Seq[(String, Option[List[PathInstruction]])]): Unit = {
      val exprs = cases.map { case (path, _) => getJson(path) }
      val replaced = GpuEquivalentExpressions.replaceMultiExpressions(exprs, conf)
      assert(replaced.length == exprs.length)
      val fields = replaced.map {
        case field @ GpuGetStructField(_: GpuMultiGetJsonObject, _, _) => field
        case other => fail(s"Expected GpuGetStructField(GpuMultiGetJsonObject), got $other")
      }
      val multiGet = fields.head.child.asInstanceOf[GpuMultiGetJsonObject]
      assert(fields.forall(_.child eq multiGet))
      assert(multiGet.paths.length == exprs.length)
      cases.zip(fields).foreach { case ((path, expected), field) =>
        assert(
          multiGet.paths(field.ordinal) === expected,
          s"Unexpected combined JNI path for $path")
      }
    }

    verifyCombinedPaths(Seq(
      "$[0]" -> Some(List(PathInstruction.Index(0L))),
      "$[2147483648]" -> None,
      "$.a[0]" -> Some(List(PathInstruction.Named("a"), PathInstruction.Index(0L))),
      "$.a[2147483648]" -> None))

    verifyCombinedPaths(Seq(
      "$[2147483648]" -> None,
      "$[9223372036854775807]" -> None))
  }

  test("the batch size of a combined extraction comes from the conf that is passed in") {
    val jsonAttr = AttributeReference("j", StringType)()
    val exprs = Seq("$.a", "$.b").map(path => GpuGetJsonObject(jsonAttr, GpuLiteral(path))(None, 0))
    val Seq(passed, active) = Seq("1m", "2m").map { size =>
      val conf = new SQLConf()
      conf.setConfString(RapidsConf.GPU_BATCH_SIZE_BYTES.key, size)
      conf
    }
    val replaced = SQLConf.withExistingConf(active) {
      GpuEquivalentExpressions.replaceMultiExpressions(exprs, passed)
    }
    val multiGets = replaced.flatMap(_.collect { case m: GpuMultiGetJsonObject => m })
    assert(multiGets.length == 2)
    multiGets.foreach(m => assert(m.otherCopyArgs == Seq(1024L * 1024)))
  }

  test("combining the same get_json_object again does not see the earlier expressions") {
    val jsonAttr = AttributeReference("j", StringType)()
    val Seq(a, b, c) = Seq("$.a", "$.b", "$.c").map { path =>
      GpuGetJsonObject(jsonAttr, GpuLiteral(path))(None, 0)
    }
    def combine(exprs: Expression*): Seq[Expression] =
      GpuEquivalentExpressions.replaceMultiExpressions(exprs, new SQLConf())
    def pathCounts(exprs: Seq[Expression]): Seq[Int] =
      exprs.flatMap(_.collect { case m: GpuMultiGetJsonObject => m.paths.length })
    assert(pathCounts(combine(a, b)) == Seq(2, 2))
    Seq(a, b).foreach(e => assert(combine(e) == Seq(e)))
    assert(pathCounts(combine(a, c)) == Seq(2, 2))
    assert(pathCounts(combine(b, c)) == Seq(2, 2))
  }

  test("a get_json_object that saves its input for verification equals no other combiner") {
    val jsonAttr = AttributeReference("j", StringType)()
    val conf = new SQLConf()
    def combiner(savePath: Option[String]): GpuExpressionCombiner =
      GpuGetJsonObject(jsonAttr, GpuLiteral("$.a"))(savePath, 0).getCombiner(conf)
    assert(combiner(None) == combiner(None))
    assert(combiner(None).hashCode == combiner(None).hashCode)
    // The expression takes the Hadoop conf of the session when it has a path to save to.
    withCpuSparkSession { _ =>
      val saving = Seq.fill(10)(combiner(Some("/not/written")))
      assert(saving.forall(c => c == c && c.hashCode == c.hashCode))
      // Compare directly too: a hash set checks the hashes before it calls equals.
      assert(saving(0) != saving(1))
      assert(saving.distinct.length == saving.length)
      assert(saving.head != combiner(None) && combiner(None) != saving.head)
      // They do not share one hash bucket.
      assert(saving.map(_.hashCode).distinct.length > 1)
    }
  }

  private def combinedProjectConf: SparkConf = new SparkConf()
    .set(RapidsConf.ENABLE_TIERED_PROJECT.key, "true")
    .set(RapidsConf.ENABLE_COMBINED_EXPRESSIONS.key, "true")
    .set(RapidsConf.ENABLE_COMBINED_EXPR_PREFIX + classOf[GpuGetJsonObject].getSimpleName, "true")

  private def jsonDf(session: SparkSession): DataFrame = {
    import session.implicits._
    Seq[String]("[7,8]", "[[7],[8]]", "[]", null, """{"a":[7]}""").toDF("j")
  }

  testSparkResultsAreEqual(
      "in-range array index stays on GPU",
      jsonDf,
      sort = true,
      existClasses = "GpuGetJsonObject") { frame =>
    frame.selectExpr("get_json_object(j, '$[1]')")
  }

  testSparkResultsAreEqual(
      "largest 32-bit array index returns null",
      jsonDf,
      sort = true,
      existClasses = "GpuGetJsonObject") { frame =>
    frame.selectExpr("get_json_object(j, '$[2147483647]')")
  }

  testSparkResultsAreEqual(
      "array index above Int.MaxValue returns null",
      jsonDf,
      sort = true,
      existClasses = "GpuGetJsonObject") { frame =>
    frame.selectExpr("get_json_object(j, '$[2147483648]')")
  }

  testSparkResultsAreEqual(
      "leading zeros do not hide an index above Int.MaxValue",
      jsonDf,
      sort = true,
      existClasses = "GpuGetJsonObject") { frame =>
    frame.selectExpr("get_json_object(j, '$[0000000000000000002147483648]')")
  }

  testSparkResultsAreEqual(
      "Long.MaxValue array index returns null",
      jsonDf,
      sort = true,
      existClasses = "GpuGetJsonObject") { frame =>
    frame.selectExpr("get_json_object(j, '$[9223372036854775807]')")
  }

  testSparkResultsAreEqual(
      "nested index above Int.MaxValue returns null",
      jsonDf,
      sort = true,
      existClasses = "GpuGetJsonObject") { frame =>
    frame.selectExpr("get_json_object(j, '$.a[2147483648]')")
  }

  testSparkResultsAreEqual(
      "wildcard followed by index above Int.MaxValue returns null",
      jsonDf,
      sort = true,
      existClasses = "GpuGetJsonObject") { frame =>
    frame.selectExpr("get_json_object(j, '$[*][2147483648]')")
  }

  testSparkResultsAreEqual(
      "combined projection keeps the in-range path",
      jsonDf,
      conf = combinedProjectConf,
      sort = true,
      existClasses = "GpuGetJsonObject") { frame =>
    frame.selectExpr(
      "get_json_object(j, '$[0]')",
      "get_json_object(j, '$[2147483648]')",
      "get_json_object(j, '$.a[0]')",
      "get_json_object(j, '$.a[2147483648]')")
  }

  testSparkResultsAreEqual(
      "combined projection of only out-of-range indexes returns null",
      jsonDf,
      conf = combinedProjectConf,
      sort = true,
      existClasses = "GpuGetJsonObject") { frame =>
    frame.selectExpr(
      "get_json_object(j, '$[2147483648]')",
      "get_json_object(j, '$[9223372036854775807]')")
  }
}
