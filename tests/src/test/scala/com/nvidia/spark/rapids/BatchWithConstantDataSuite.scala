/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.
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

import ai.rapids.cudf.ColumnVector
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.jni.{GpuSplitAndRetryOOM, RmmSpark}

import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.GenericInternalRow
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.unsafe.types.UTF8String

/**
 * Unit tests for utility methods in [[ BatchWithConstantDataUtils ]]
 */
class BatchWithConstantDataSuite extends RmmSparkRetrySuiteBase {

  test("test splitting constant data into groups") {
    val maxGpuColumnSizeBytes = 1000L
    val (_, constantValues, rowCounts, schema) = getSampleConstantData
    val constantRows = ConstantRowData.from(constantValues, rowCounts)
    val resultGroups = BatchWithConstantDataUtils.splitConstantDataIntoGroups(
      constantRows, schema, maxGpuColumnSizeBytes)
    val resultRowCounts = resultGroups.flatMap(_.map(_.rowNum)).sum
    val expectedRowCounts = constantRows.map(_.rowNum).sum
    assert(resultRowCounts == expectedRowCounts)
  }

  test("test splitting constant data into halves") {
    val (_, constantValues, rowCounts, _) = getSampleConstantData
    val constantRows = ConstantRowData.from(constantValues, rowCounts)
    val resultGroups = BatchWithConstantDataUtils.splitConstantDataInHalf(constantRows)
    val resultRowCounts = resultGroups.flatMap(_.map(_.rowNum)).sum
    val expectedRowCounts = constantRows.map(_.rowNum).sum
    assert(resultRowCounts == expectedRowCounts)
  }

  test("binary constant values respect column size limit and reject oversized single values") {
    val schema = StructType(Array(StructField("bin_part", BinaryType)))
    val row8 = new GenericInternalRow(Array[Any](Array.fill[Byte](8)(1.toByte)))
    val groups = BatchWithConstantDataUtils.splitConstantDataIntoGroups(
      Array(ConstantRowData(row8, 0), ConstantRowData(row8, 5)), schema, 16L)
    assert(groups.map(_.map(_.rowNum).sum).toSeq == Seq(2, 2, 1))

    val oversized = new GenericInternalRow(Array[Any](Array.fill[Byte](20)(2.toByte)))
    assertThrows[IllegalArgumentException] {
      BatchWithConstantDataUtils.splitConstantDataIntoGroups(
        Array(ConstantRowData(oversized, 1)), schema, 16L)
    }
  }

  test("struct constant values are sized by their largest variable-width child") {
    val schema = StructType(Array(StructField("_partition", StructType(Array(
      StructField("id", IntegerType),
      StructField("name", StringType),
      StructField("raw", BinaryType))))))
    val row = new GenericInternalRow(Array[Any](new GenericInternalRow(
      Array[Any](1, UTF8String.fromString("abcdefgh"), Array.fill[Byte](4)(1.toByte)))))
    val groups = BatchWithConstantDataUtils.splitConstantDataIntoGroups(
      Array(ConstantRowData(row, 5)), schema, 16L)
    assert(groups.map(_.map(_.rowNum).sum).toSeq == Seq(2, 2, 1))
  }

  test("test adding constant values to batch with OOM split and retry - unhandled") {
    // This test uses single-row constant values that should throw a GpuSplitAndRetryOOM exception
    // when a retry is forced.
    val maxGpuColumnSizeBytes = 1000L
    val (_, constantValues, _, constantSchema) = getSampleConstantData
    closeOnExcept(buildBatch(getSampleValueData)) { valueBatch =>
      val resultBatchIter = BatchWithConstantDataUtils.addConstantValuesToBatch(valueBatch,
        Array(1), constantValues.take(1), constantSchema, maxGpuColumnSizeBytes)
      RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)
      withResource(resultBatchIter) { _ =>
        assertThrows[GpuSplitAndRetryOOM] {
          resultBatchIter.next()
        }
      }
    }
  }

  test("test adding constant values to batch with OOM split and retry") {
    // This test should split the input batch and process them when a retry is forced.
    val maxGpuColumnSizeBytes = 1000L
    val (constantColumns, constantValues, rowCounts, constantSchema) = getSampleConstantData
    withResource(buildBatch(getSampleValueData)) { valueBatch =>
      withResource(buildBatch(constantColumns)) { constantBatch =>
        withResource(GpuColumnVector.combineColumns(valueBatch, constantBatch)) { expectedBatch =>
          // we incRefCounts here because `addConstantValuesToBatch` takes ownership of
          // `valueBatch`, but we are keeping it alive since its columns are part of
          // `expectedBatch`
          GpuColumnVector.incRefCounts(valueBatch)
          val resultBatchIter = BatchWithConstantDataUtils.addConstantValuesToBatch(valueBatch,
            rowCounts, constantValues, constantSchema, maxGpuColumnSizeBytes)
          withResource(resultBatchIter) { _ =>
            RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
              RmmSpark.OomInjectionType.GPU.ordinal, 0)
            // Assert that the final count of rows matches expected batch
            // We also need to close each batch coming from `resultBatchIter`.
            val rowCounts = resultBatchIter.map(withResource(_) {
              _.numRows()
            }).sum
            assert(rowCounts == expectedBatch.numRows())
          }
        }
      }
    }
  }

  private def getSampleConstantData: (Array[Array[String]], Array[InternalRow], Array[Long],
      StructType) = {
    val schema = StructType(Array(
      StructField("k0", StringType),
      StructField("k1", StringType)
    ))
    val constantColumns = Array(
      Array("pk1", "pk1", "pk2", "pk3", "pk3", "pk3", null, null, "pk4", "pk4"),
      Array("sk1", "sk1", null, "sk2", "sk2", "sk2", "sk3", "sk3", "sk3", "sk3")
    )
    // Constant values with counts from above sample
    // Declaring it directly instead of calculating from above to avoid code complexity in tests
    val constantValues = Array(
      Array("pk1", "sk1"),
      Array("pk2", null),
      Array("pk3", "sk2"),
      Array(null, "sk3"),
      Array("pk4", "sk3")
    )
    val rowCounts = Array(2L, 1L, 3L, 2L, 2L)
    (constantColumns, constantValues.map(toInternalRow), rowCounts, schema)
  }

  test("GpuColumnarBatchWithPartitionValuesIterator handles zero-row chunks") {
    val partSchema = StructType(Array(StructField("p", StringType)))
    val partValues = Array(toInternalRow(Array("p0")), toInternalRow(Array("p1")))
    val partRowNums = Array(2L, 2L)
    val batches = Seq(
      buildBatch(Array(Array.empty[String])),
      buildBatch(Array(Array("a", "b"))),
      buildBatch(Array(Array.empty[String])),
      buildBatch(Array(Array("c", "d"))),
      buildBatch(Array(Array.empty[String]))
    )
    val iter = new GpuColumnarBatchWithPartitionValuesIterator(
      batches.iterator, partValues, partRowNums, partSchema, 1000L)
    val collected = iter.map { batch =>
      withResource(batch) { b =>
        assert(b.numCols() == 2)
        val n = b.numRows()
        if (n == 0) {
          Seq.empty[(String, String)]
        } else {
          withResource(b.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { vCol =>
            withResource(b.column(1).asInstanceOf[GpuColumnVector].copyToHost()) { pCol =>
              (0 until n).map(i => (vCol.getUTF8String(i).toString, pCol.getUTF8String(i).toString))
            }
          }
        }
      }
    }.toSeq
    assert(collected.map(_.length) == Seq(0, 2, 0, 2, 0))
    assert(collected.flatten == Seq(("a", "p0"), ("b", "p0"), ("c", "p1"), ("d", "p1")))
  }

  private def getSampleValueData: Array[Array[String]] = {
    Array(
      Array("v00", "v01", "v02", "v03", "v04", "v05", "v06", "v07", "v08", "v09"),
      Array("v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19")
    )
  }

  private def toInternalRow(values: Array[String]): InternalRow = {
    val utfStrings = values.map(v => UTF8String.fromString(v).asInstanceOf[Any])
    new GenericInternalRow(utfStrings)
  }

  private def buildBatch(data: Array[Array[String]]): ColumnarBatch = {
    val numRows = data.head.length
    val colVectors = data.map(v =>
      GpuColumnVector.from(ColumnVector.fromStrings(v: _*), StringType))
    new ColumnarBatch(colVectors.toArray, numRows)
  }
}