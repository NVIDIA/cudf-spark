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
{"spark":["400db173","410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package com.databricks.sql.transaction.tahoe.rapids

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.expressions.{CreateNamedStruct, Expression, Literal}
import org.apache.spark.sql.catalyst.expressions.aggregate.{Count, First, Min, Sum}
import org.apache.spark.sql.types.{BooleanType, LongType, NullType, StructField, StructType}

class GpuWriteIntoDeltaCommandStatsSuite extends AnyFunSuite {
  private val dataSchema = StructType(Seq(
    StructField("selected", LongType),
    StructField("nested", StructType(Seq(
      StructField("low", LongType),
      StructField("high", LongType),
      StructField("flag", BooleanType))))))

  private def namedStruct(fields: (String, Expression)*): CreateNamedStruct =
    CreateNamedStruct(fields.flatMap { case (name, value) => Seq(Literal(name), value) })

  private def count: Expression =
    Count(Seq(Literal(1L))).toAggregateExpression()

  private def minLong: Expression =
    Min(Literal(1L)).toAggregateExpression()

  private def nullCount: Expression =
    Sum(Literal(1L)).toAggregateExpression()

  private def minMaxStruct(
      selectedAggregate: Expression = minLong,
      nestedFieldOrder: Seq[String] = Seq("low", "high")): CreateNamedStruct = {
    val nestedFields = nestedFieldOrder.map(_ -> minLong)
    namedStruct(
      "selected" -> selectedAggregate,
      "nested" -> namedStruct(nestedFields: _*))
  }

  private def nullCountStruct: CreateNamedStruct =
    namedStruct(
      "selected" -> nullCount,
      "nested" -> namedStruct(
        "low" -> nullCount,
        "high" -> nullCount,
        "flag" -> nullCount))

  private def statsExpr(
      minValues: Expression = minMaxStruct(),
      maxValues: Expression = minMaxStruct(),
      trailingFields: Seq[(String, Expression)] = Seq.empty): CreateNamedStruct = {
    namedStruct((
      Seq(
        "numRecords" -> count,
        "minValues" -> minValues,
        "maxValues" -> maxValues,
        "nullCount" -> nullCountStruct) ++ trailingFields): _*)
  }

  private def extract(expr: Expression) =
    GpuWriteIntoDeltaCommandStats.extractStatsCollectionSchema(dataSchema, expr)

  private def extractError(expr: Expression): String = extract(expr) match {
    case Left(error) => error
    case Right(schema) => fail(s"Expected validation to fail, found ${schema.simpleString}")
  }

  test("accept nested stats with nullable and non-skipping-eligible leaves") {
    assert(extract(statsExpr()) == Right(dataSchema))
  }

  test("accept an empty statistics layout") {
    val nullValue = Literal.create(null, NullType)
    val expr = namedStruct(
      "numRecords" -> count,
      "minValues" -> nullValue,
      "maxValues" -> nullValue,
      "nullCount" -> nullValue)

    assert(extract(expr) == Right(StructType(Nil)))
  }

  test("do not use a nested user nullCount field as the outer statistics field") {
    val expr = namedStruct(
      "numRecords" -> count,
      "minValues" -> namedStruct(
        "nullCount" -> namedStruct("selected" -> minLong)),
      "maxValues" -> minMaxStruct())

    val error = extractError(expr)
    assert(error.contains("no nullCount field"))
  }

  test("reject aggregates in an extra outer field") {
    val expr = statsExpr(trailingFields = Seq(
      "expressionStats" -> namedStruct("selected" -> minLong)))

    val error = extractError(expr)
    assert(error.contains("aggregate-bearing outer fields have unsupported order"))
  }

  test("reject a minValues shape that differs from nullCount") {
    val expr = statsExpr(minValues = minMaxStruct(
      nestedFieldOrder = Seq("high", "low")))

    val error = extractError(expr)
    assert(error.contains("minValues.nested has fields"))
  }

  test("reject aggregate buffers that differ from the GPU slot layout") {
    val first = First(Literal(1L), ignoreNulls = false).toAggregateExpression()
    val expr = statsExpr(minValues = minMaxStruct(selectedAggregate = first))

    val error = extractError(expr)
    assert(error.contains("aggregate buffer types do not match"))
  }

  test("reject an unexpected outer statistics field order") {
    val expr = namedStruct(
      "numRecords" -> count,
      "maxValues" -> minMaxStruct(),
      "minValues" -> minMaxStruct(),
      "nullCount" -> nullCountStruct)

    val error = extractError(expr)
    assert(error.contains("outer fields have unsupported order"))
  }
}
