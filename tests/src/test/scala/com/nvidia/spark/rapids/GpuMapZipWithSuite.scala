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

import scala.collection.JavaConverters._

import org.apache.spark.sql.Row
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims.{DataFrame, SparkSession}
import org.apache.spark.sql.types.{ArrayType, BinaryType, IntegerType, MapType, StructField, StructType}

class GpuMapZipWithSuite extends SparkQueryCompareTestSuite {

  private val intMapType = MapType(IntegerType, IntegerType, valueContainsNull = true)
  private val pairSchema = StructType(Seq(
    StructField("m1", intMapType, nullable = true),
    StructField("m2", intMapType, nullable = true)))

  // Uneven multi-row maps reproducing https://github.com/NVIDIA/cudf-spark/issues/17281:
  // row 0 has a single entry while row 1 has five/shuffled entries; row 2 is an empty
  // map, row 3 is null, row 4 has only keys missing from the other map.
  private val unevenRows = Seq(
    Row(Map(1 -> 10), Map(1 -> 100)),
    Row(Map(10 -> 1, 20 -> 2, 30 -> 3, 40 -> 4, 50 -> 5),
      Map(50 -> 50, 30 -> 30, 10 -> 10, 60 -> 60, 20 -> 20)),
    Row(Map.empty[Int, Int], Map(7 -> 70, 8 -> 80)),
    Row(null, Map(9 -> 90)),
    Row(Map(100 -> 1, 200 -> 2), Map(300 -> 3)))

  private def unevenDf(spark: SparkSession) =
    spark.createDataFrame(unevenRows.asJava, pairSchema)

  private def zipWithLambdas(lambda: String) = { df: DataFrame =>
    df.selectExpr(s"map_zip_with(m1, m2, $lambda) as z")
  }

  testSparkResultsAreEqual("map_zip_with uneven multi-row maps key",
    spark => unevenDf(spark), skipCanonicalizationCheck = true) { df =>
    zipWithLambdas("(k, v1, v2) -> k")(df)
  }

  testSparkResultsAreEqual("map_zip_with uneven multi-row maps left value",
    spark => unevenDf(spark), skipCanonicalizationCheck = true) { df =>
    zipWithLambdas("(k, v1, v2) -> v1")(df)
  }

  testSparkResultsAreEqual("map_zip_with uneven multi-row maps right value",
    spark => unevenDf(spark), skipCanonicalizationCheck = true) { df =>
    zipWithLambdas("(k, v1, v2) -> v2")(df)
  }

  testSparkResultsAreEqual("map_zip_with uneven multi-row maps coalesce sum",
    spark => unevenDf(spark), skipCanonicalizationCheck = true) { df =>
    zipWithLambdas("(k, v1, v2) -> coalesce(v1, 0) + coalesce(v2, 0)")(df)
  }

  testSparkResultsAreEqual("map_zip_with uneven multi-row maps with outer column",
    spark => {
      val rows = unevenRows.zipWithIndex.map { case (row, i) =>
        Row(row.get(0), row.get(1), i + 1)
      }
      spark.createDataFrame(rows.asJava, StructType(pairSchema.fields :+
        StructField("c", IntegerType, nullable = false)))
    },
    skipCanonicalizationCheck = true) { df =>
    df.selectExpr(
      "map_zip_with(m1, m2, (k, v1, v2) -> coalesce(v1, 0) + coalesce(v2, 0) + c) as z")
  }

  testSparkResultsAreEqual("map_zip_with binary keys and values",
    spark => {
      val binKey = MapType(BinaryType, IntegerType, valueContainsNull = true)
      val schema = StructType(Seq(
        StructField("m1", binKey, nullable = true),
        StructField("m2", binKey, nullable = true)))
      def b(xs: Int*): Array[Byte] = xs.map(Int.box).map(_.toByte).toArray
      val rows = Seq(
        Row(Map(b(0x01, 0x02) -> 4, b(0x02, 0x01) -> 5, b(0x01, 0x03) -> 8),
          Map(b(0x02, 0x01) -> 7, b(0x01, 0x02) -> 3, b(0x01, 0x01) -> 6)),
        Row(Map(b(0x09) -> 1), Map(b(0x0a) -> 2, b(0x09) -> 3)))
      spark.createDataFrame(rows.asJava, schema)
    },
    skipCanonicalizationCheck = true) { df =>
    df.selectExpr(
      "map_zip_with(m1, m2, (k, l, r) -> l) as zl",
      "map_zip_with(m1, m2, (k, l, r) -> r) as zr")
  }

  // Reproduces https://github.com/NVIDIA/cudf-spark/issues/16858 with binary keys
  // and binary values using the original SQL literals. A concat(k, l, r) lambda
  // is intentionally not covered: Concat on binary inputs is not GPU-supported
  // (GpuCpuBridge rejects it), independent of map_zip_with.
  testSparkResultsAreEqual("map_zip_with binary keys and binary values",
    spark => spark.sql(
      """
        |select
        |  map_zip_with(
        |    map(X'0102', X'04', X'0201', X'05', X'0103', X'08'),
        |    map(X'0201', X'07', X'0102', X'03', X'0101', X'06'),
        |    (k, l, r) -> l) as zl,
        |  map_zip_with(
        |    map(X'0102', X'04', X'0201', X'05', X'0103', X'08'),
        |    map(X'0201', X'07', X'0102', X'03', X'0101', X'06'),
        |    (k, l, r) -> r) as zr
        |""".stripMargin), skipCanonicalizationCheck = true) { df => df }

  testSparkResultsAreEqual("map_zip_with array keys",
    spark => {
      val arrKey = MapType(ArrayType(IntegerType, containsNull = true), IntegerType,
        valueContainsNull = true)
      val schema = StructType(Seq(
        StructField("m1", arrKey, nullable = true),
        StructField("m2", arrKey, nullable = true)))
      val rows = Seq(
        Row(Map(Seq(1, 2) -> 10, Seq(3) -> 30),
          Map(Seq(3) -> 300, Seq(1, 2) -> 100, Seq(7) -> 700)),
        Row(Map(Seq(4, 5, 6) -> 40),
          Map.empty[Seq[Int], Int]))
      spark.createDataFrame(rows.asJava, schema)
    },
    skipCanonicalizationCheck = true) { df =>
    df.selectExpr(
      "map_zip_with(m1, m2, (k, v1, v2) -> v1) as zl",
      "map_zip_with(m1, m2, (k, v1, v2) -> v2) as zr")
  }

  testSparkResultsAreEqual("map_zip_with struct keys",
    spark => {
      val structKey = StructType(Seq(
        StructField("a", IntegerType, nullable = false),
        StructField("b", IntegerType, nullable = true)))
      val stMap = MapType(structKey, IntegerType, valueContainsNull = true)
      val schema = StructType(Seq(
        StructField("m1", stMap, nullable = true),
        StructField("m2", stMap, nullable = true)))
      val rows = Seq(
        Row(Map(Row(1, 10) -> 100, Row(2, null) -> 200),
          Map(Row(2, null) -> 20, Row(3, 30) -> 300)),
        Row(Map.empty[Row, Int], Map(Row(1, 10) -> 1)))
      spark.createDataFrame(rows.asJava, schema)
    },
    skipCanonicalizationCheck = true) { df =>
    df.selectExpr(
      "map_zip_with(m1, m2, (k, v1, v2) -> v1) as zl",
      "map_zip_with(m1, m2, (k, v1, v2) -> v2) as zr")
  }

  testSparkResultsAreEqual("map_zip_with null and empty values",
    spark => spark.sql(
      """
        |select map_zip_with(
        |  map(1, cast(null as int), 2, 5),
        |  map(1, 7, 3, cast(null as int)),
        |  (k, v1, v2) -> coalesce(v1, -1) + coalesce(v2, -2)) as z
        |""".stripMargin), skipCanonicalizationCheck = true) { df => df }
}
