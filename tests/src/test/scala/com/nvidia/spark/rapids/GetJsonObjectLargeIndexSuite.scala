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

import org.apache.spark.sql.rapids.shims.TrampolineConnectShims._

/**
 * Array indexes above Int.MaxValue are valid Spark paths and select nothing.
 * The GPU path used to throw while building the JNI instruction.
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
    // Separate wildcards already select nothing. Keep that behavior.
    assert(prepared("$.*").isEmpty)
    assert(prepared("$[not-an-index]").isEmpty)
  }

  private def jsonDf(session: SparkSession): DataFrame = {
    import session.implicits._
    Seq[String]("[7,8]", "[]", null, """{"a":[7]}""").toDF("j")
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
      "combined projection keeps the in-range path",
      jsonDf,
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
      sort = true,
      existClasses = "GpuGetJsonObject") { frame =>
    frame.selectExpr(
      "get_json_object(j, '$[2147483648]')",
      "get_json_object(j, '$[9223372036854775807]')")
  }
}
