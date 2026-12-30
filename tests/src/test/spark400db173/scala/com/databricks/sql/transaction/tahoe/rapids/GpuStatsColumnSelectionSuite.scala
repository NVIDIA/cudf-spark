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

import com.databricks.sql.transaction.tahoe.actions.Metadata
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.types.{DataType, LongType, MetadataBuilder, StructField, StructType}

class GpuStatsColumnSelectionSuite extends AnyFunSuite {
  private def mappedField(
      logicalName: String,
      physicalName: String,
      dataType: DataType = LongType): StructField = {
    val metadata = new MetadataBuilder()
      .putString("delta.columnMapping.physicalName", physicalName)
      .build()
    StructField(logicalName, dataType, metadata = metadata)
  }

  test("explicit stats columns select the new logical column after a physical name collision") {
    val schema = StructType(Seq(
      mappedField("amount_old", "amount"),
      mappedField("amount", "col-new")))
    val deltaMetadata = Metadata(
      schemaString = schema.json,
      configuration = Map(
        "delta.columnMapping.mode" -> "name",
        "delta.dataSkippingStatsColumns" -> "amount",
        "delta.dataSkippingNumIndexedCols" -> "1"))

    val selection = GpuStatsColumnSelection.fromMetadata(deltaMetadata, schema)

    assert(selection.tableDataSchema.fieldNames === Array("col-new"))
    assert(selection.numIndexedCols === -1)
  }

  test("explicit stats columns map whole nested structs and parent+child overlaps") {
    val innerSchema = StructType(Seq(
      mappedField("deepFirst", "deep-first-physical"),
      mappedField("deepSecond", "deep-second-physical")))
    val nestedSchema = StructType(Seq(
      mappedField("first", "first-physical"),
      mappedField("inner", "inner-physical", innerSchema),
      mappedField("last", "last-physical")))
    val tableSchema = StructType(Seq(
      mappedField("before", "before-physical"),
      mappedField("nested", "nested-physical", nestedSchema),
      mappedField("selected", "selected-physical")))

    val wholeMetadata = Metadata(
      schemaString = tableSchema.json,
      configuration = Map(
        "delta.columnMapping.mode" -> "name",
        "delta.dataSkippingStatsColumns" -> "selected,nested",
        "delta.dataSkippingNumIndexedCols" -> "1"))

    val wholeSelection = GpuStatsColumnSelection.fromMetadata(wholeMetadata, tableSchema)

    assert(wholeSelection.tableDataSchema.fieldNames ===
      Array("nested-physical", "selected-physical"))
    val selectedNested = wholeSelection.tableDataSchema("nested-physical")
      .dataType.asInstanceOf[StructType]
    assert(selectedNested.fieldNames ===
      Array("first-physical", "inner-physical", "last-physical"))
    val selectedInner = selectedNested("inner-physical").dataType.asInstanceOf[StructType]
    assert(selectedInner.fieldNames === Array("deep-first-physical", "deep-second-physical"))
    assert(wholeSelection.numIndexedCols === -1)

    val parentAndChildMetadata = Metadata(
      schemaString = tableSchema.json,
      configuration = Map(
        "delta.columnMapping.mode" -> "name",
        "delta.dataSkippingStatsColumns" -> "NeStEd,nested.first"))

    val parentAndChildSelection =
      GpuStatsColumnSelection.fromMetadata(parentAndChildMetadata, tableSchema)

    assert(parentAndChildSelection.tableDataSchema.fieldNames === Array("nested-physical"))
    val selectedChild = parentAndChildSelection.tableDataSchema("nested-physical")
      .dataType.asInstanceOf[StructType]
    assert(selectedChild.fieldNames === Array("first-physical"))
    assert(parentAndChildSelection.numIndexedCols === -1)
  }

  test("stats column selection excludes partition columns and handles empty list and fallback") {
    val tableSchema = StructType(Seq(
      StructField("part", LongType),
      StructField("first", LongType),
      StructField("second", LongType)))

    val partitionedMetadata = Metadata(
      schemaString = tableSchema.json,
      partitionColumns = Seq("part"),
      configuration = Map(
        "delta.dataSkippingStatsColumns" -> "part,second",
        "delta.dataSkippingNumIndexedCols" -> "1"))

    val partitionedSelection =
      GpuStatsColumnSelection.fromMetadata(partitionedMetadata, tableSchema)

    assert(partitionedSelection.tableDataSchema.fieldNames === Array("second"))
    assert(partitionedSelection.numIndexedCols === -1)

    val emptyMetadata = Metadata(
      schemaString = tableSchema.json,
      configuration = Map(
        "delta.dataSkippingStatsColumns" -> "",
        "delta.dataSkippingNumIndexedCols" -> "3"))

    val emptySelection = GpuStatsColumnSelection.fromMetadata(emptyMetadata, tableSchema)

    assert(emptySelection.tableDataSchema.isEmpty)
    assert(emptySelection.numIndexedCols === -1)

    val indexedColumnSchema = StructType(Seq(StructField("indexed", LongType)))
    val countMetadata = Metadata(
      schemaString = tableSchema.json,
      configuration = Map("delta.dataSkippingNumIndexedCols" -> "7"))

    val countSelection =
      GpuStatsColumnSelection.fromMetadata(countMetadata, indexedColumnSchema)

    assert(countSelection.tableDataSchema === indexedColumnSchema)
    assert(countSelection.numIndexedCols === 7)
  }

  test("explicit stats columns keep logical names when column mapping is none") {
    val nestedSchema = StructType(Seq(
      mappedField("low", "col-stale-low"),
      mappedField("high", "col-stale-high")))
    val tableSchema = StructType(Seq(
      mappedField("first", "col-stale-first"),
      mappedField("a", "col-stale-a"),
      mappedField("nested", "col-stale-nested", nestedSchema)))

    val wholeMetadata = Metadata(
      schemaString = tableSchema.json,
      configuration = Map(
        "delta.columnMapping.mode" -> "none",
        "delta.dataSkippingStatsColumns" -> "a,nested",
        "delta.dataSkippingNumIndexedCols" -> "1"))

    val wholeSelection = GpuStatsColumnSelection.fromMetadata(wholeMetadata, tableSchema)

    assert(wholeSelection.tableDataSchema.fieldNames === Array("a", "nested"))
    val selectedNested = wholeSelection.tableDataSchema("nested").dataType.asInstanceOf[StructType]
    assert(selectedNested.fieldNames === Array("low", "high"))
    assert(wholeSelection.numIndexedCols === -1)

    val leafMetadata = Metadata(
      schemaString = tableSchema.json,
      configuration = Map(
        "delta.dataSkippingStatsColumns" -> "nested.low",
        "delta.dataSkippingNumIndexedCols" -> "1"))

    val leafSelection = GpuStatsColumnSelection.fromMetadata(leafMetadata, tableSchema)

    assert(leafSelection.tableDataSchema.fieldNames === Array("nested"))
    val selectedLeaf = leafSelection.tableDataSchema("nested").dataType.asInstanceOf[StructType]
    assert(selectedLeaf.fieldNames === Array("low"))
    assert(leafSelection.numIndexedCols === -1)
  }
}
