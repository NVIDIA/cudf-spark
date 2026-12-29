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
{"spark":["430"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.shims.spark430

import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.shims.SparkShimImpl
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.sql.catalyst.expressions.{AttributeReference, CsvToStructs, FormatNumber,
  GetJsonObject, JsonToStructs, Literal, MonotonicallyIncreasingID, RegExpExtract,
  RegExpExtractAll, RegExpReplace, StringTranslate, StructsToCsv}
import org.apache.spark.sql.catalyst.trees.Origin
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuAnsiCeil, GpuAnsiFloor}
import org.apache.spark.sql.types.{DoubleType, IntegerType, StringType, StructType}

class SparkShimsSuite extends AnyFunSuite with FQSuiteName {
  private val checksumEnabledKey = RowBasedShuffleChecksumConf.ChecksumEnabledKey
  private val fullRetryKey = RowBasedShuffleChecksumConf.ChecksumMismatchFullRetryKey

  test("spark shims version") {
    assert(ShimLoader.getShimVersion === SparkShimVersion(4, 3, 0))
  }

  test("shuffle manager class") {
    assert(ShimLoader.getRapidsShuffleManagerClass ===
      classOf[com.nvidia.spark.rapids.spark430.RapidsShuffleManager].getCanonicalName)
  }

  test("row-based shuffle checksum defaults to enabled") {
    val sqlConf = new SQLConf()
    assert(sqlConf.shuffleOrderIndependentChecksumEnabled)
    assert(sqlConf.shuffleChecksumMismatchFullRetryEnabled)
    assert(RowBasedShuffleChecksumConf.isEnabled(sqlConf, new SparkConf(false)))
  }

  test("row-based shuffle checksum uses SparkConf when SQLConf is unset") {
    val sparkConf = new SparkConf(false)
      .set(checksumEnabledKey, "false")
      .set(fullRetryKey, "false")

    assert(!RowBasedShuffleChecksumConf.isEnabled(new SQLConf(), sparkConf))
  }

  test("row-based shuffle checksum uses SQLConf when present") {
    val sqlConf = new SQLConf()
    sqlConf.setConfString(checksumEnabledKey, "false")
    sqlConf.setConfString(fullRetryKey, "false")
    val sparkConf = new SparkConf(false)
      .set(checksumEnabledKey, "true")
      .set(fullRetryKey, "true")

    assert(!RowBasedShuffleChecksumConf.isEnabled(sqlConf, sparkConf))
  }

  test("bridge clone-safe stateful expressions are not marked stateful") {
    val strAttr = AttributeReference("s", StringType)()
    val structType = new StructType().add("a", IntegerType)
    val structAttr = AttributeReference("st", structType)()
    val cloneSafe = Seq(
      CsvToStructs(structType, Map.empty, strAttr),
      FormatNumber(Literal(1.5), Literal(2)),
      GetJsonObject(strAttr, Literal("$.a")),
      JsonToStructs(structType, Map.empty, strAttr),
      RegExpExtract(strAttr, Literal("a"), Literal(0)),
      RegExpExtractAll(strAttr, Literal("a"), Literal(0)),
      RegExpReplace(strAttr, Literal("a"), Literal("b")),
      StringTranslate(strAttr, Literal("a"), Literal("b")),
      StructsToCsv(Map.empty, structAttr))

    cloneSafe.foreach { expr =>
      assert(expr.stateful, s"Expected Spark 4.3 to mark ${expr.prettyName} as stateful")
      assert(!SparkShimImpl.isExpressionStateful(expr),
        s"Expected ${expr.prettyName} to be treated as clone-safe")
    }
    assert(SparkShimImpl.isExpressionStateful(MonotonicallyIncreasingID()))
  }

  test("GpuAnsiFloor and GpuAnsiCeil preserve expression origin") {
    val origin = Origin(line = Some(7), startPosition = Some(12),
      sqlText = Some("SELECT floor(x), ceil(x)"))
    val child = AttributeReference("x", DoubleType)()
    val newChild = AttributeReference("y", DoubleType)()
    val floor = GpuAnsiFloor(child)(origin)
    val ceil = GpuAnsiCeil(child)(origin)
    assert(floor.origin === origin)
    assert(ceil.origin === origin)
    assert(floor.withNewChildren(Seq(newChild)).origin === origin)
    assert(ceil.withNewChildren(Seq(newChild)).origin === origin)
  }

}
