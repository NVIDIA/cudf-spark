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
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.execution.datasources.v2

import ai.rapids.cudf.{Rmm, Table}
import com.nvidia.spark.rapids.{GpuColumnVector, GpuDataWriter, RmmSparkRetrySuiteBase}
import com.nvidia.spark.rapids.Arm.withResource

import org.apache.spark.sql.catalyst.ProjectingInternalRow
import org.apache.spark.sql.catalyst.util.ReplaceDataProjections
import org.apache.spark.sql.connector.write.WriterCommitMessage
import org.apache.spark.sql.types.{DataType, IntegerType, LongType, StringType, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuReplaceDataWritingSparkTaskSuite extends RmmSparkRetrySuiteBase {
  private val rowSchema = new StructType()
    .add("partition", IntegerType)
    .add("value", LongType)
  private val metadataSchema = new StructType()
    .add("_file", StringType)
    .add("_row_id", LongType)

  private def intValues(batch: ColumnarBatch, ordinal: Int): Seq[Int] = {
    withResource(batch.column(ordinal).asInstanceOf[GpuColumnVector].copyToHost()) { column =>
      (0 until batch.numRows()).map(column.getInt)
    }
  }

  private def longValues(batch: ColumnarBatch, ordinal: Int): Seq[Option[Long]] = {
    withResource(batch.column(ordinal).asInstanceOf[GpuColumnVector].copyToHost()) { column =>
      (0 until batch.numRows()).map { row =>
        if (column.isNullAt(row)) None else Some(column.getLong(row))
      }
    }
  }

  private def stringValues(batch: ColumnarBatch, ordinal: Int): Seq[String] = {
    withResource(batch.column(ordinal).asInstanceOf[GpuColumnVector].copyToHost()) { column =>
      (0 until batch.numRows()).map(row => column.getUTF8String(row).toString)
    }
  }

  private def buildBatch(): ColumnarBatch = {
    withResource(new Table.TestBuilder()
        .column(Int.box(1), 2, 3)
        .column(Int.box(0), 1, 1)
        .column(Long.box(10L), 20L, 30L)
        .column("file:///a.parquet", "file:///b.parquet", "file:///c.parquet")
        .column(Long.box(101L), null.asInstanceOf[java.lang.Long], 103L)
        .build()) { table =>
      GpuColumnVector.from(table,
        Array[DataType](IntegerType, IntegerType, LongType, StringType, LongType))
    }
  }

  private class RecordingWriter(
      failOnWrite: Boolean = false,
      onWrite: () => Unit = () => ()) extends GpuDataWriter {
    var plainCalls = 0
    var metadataCalls = 0
    var partitions = Seq.empty[Int]
    var values = Seq.empty[Option[Long]]
    var files = Seq.empty[String]
    var rowIds = Seq.empty[Option[Long]]

    override def write(record: ColumnarBatch): Unit = withResource(record) { _ =>
      plainCalls += 1
      onWrite()
      if (failOnWrite) {
        throw new RuntimeException("simulated write failure")
      }
      partitions ++= intValues(record, 0)
      values ++= longValues(record, 1)
    }

    override def write(metadata: ColumnarBatch, record: ColumnarBatch): Unit = {
      metadataCalls += 1
      onWrite()
      if (failOnWrite) {
        throw new RuntimeException("simulated write failure")
      }
      partitions ++= intValues(record, 0)
      values ++= longValues(record, 1)
      files ++= stringValues(metadata, 0)
      rowIds ++= longValues(metadata, 1)
    }

    override def commit(): WriterCommitMessage = null
    override def abort(): Unit = ()
    override def close(): Unit = ()
  }

  private class ReplaceTask(projs: ReplaceDataProjections)
      extends GpuReplaceDataWritingSparkTask(projs) {
    def writeBatch(writer: GpuDataWriter, batch: ColumnarBatch): Unit = write(writer, batch)
  }

  Seq(false, true).foreach { withMetadata =>
    test(s"close input batch without leaks or double-close (metadata=$withMetadata)") {
      val projs = ReplaceDataProjections(
        ProjectingInternalRow(rowSchema, Seq(1, 2)),
        if (withMetadata) Some(ProjectingInternalRow(metadataSchema, Seq(3, 4))) else None)
      val allocatedBefore = Rmm.getTotalBytesAllocated
      val batch = buildBatch()
      val inputColumns = GpuColumnVector.extractBases(batch)
      assert(Rmm.getTotalBytesAllocated > allocatedBefore)

      var unprojectedRefCountDuringWrite = -1
      var projectedRefCountsDuringWrite = Seq.empty[Int]
      val writer = new RecordingWriter(onWrite = () => {
        unprojectedRefCountDuringWrite = inputColumns(0).getRefCount
        projectedRefCountsDuringWrite = Seq(
          inputColumns(1).getRefCount, inputColumns(2).getRefCount)
      })

      new ReplaceTask(projs).writeBatch(writer, batch)

      assert(unprojectedRefCountDuringWrite == 0)
      assert(projectedRefCountsDuringWrite == Seq(1, 1))
      assert(inputColumns.forall(_.getRefCount == 0))
      assert(Rmm.getTotalBytesAllocated == allocatedBefore)
      assert(writer.plainCalls == (if (withMetadata) 0 else 1))
      assert(writer.metadataCalls == (if (withMetadata) 1 else 0))
      assert(writer.partitions == Seq(0, 1, 1))
      assert(writer.values == Seq(Some(10L), Some(20L), Some(30L)))
      if (withMetadata) {
        assert(writer.files == Seq("file:///a.parquet", "file:///b.parquet", "file:///c.parquet"))
        assert(writer.rowIds == Seq(Some(101L), None, Some(103L)))
      } else {
        assert(writer.files.isEmpty)
        assert(writer.rowIds.isEmpty)
      }
    }

    test(s"close input batch when writer fails (metadata=$withMetadata)") {
      val projs = ReplaceDataProjections(
        ProjectingInternalRow(rowSchema, Seq(1, 2)),
        if (withMetadata) Some(ProjectingInternalRow(metadataSchema, Seq(3, 4))) else None)
      val allocatedBefore = Rmm.getTotalBytesAllocated
      val batch = buildBatch()
      val inputColumns = GpuColumnVector.extractBases(batch)
      assert(Rmm.getTotalBytesAllocated > allocatedBefore)

      val writer = new RecordingWriter(failOnWrite = true)
      intercept[RuntimeException] {
        new ReplaceTask(projs).writeBatch(writer, batch)
      }

      assert(inputColumns.forall(_.getRefCount == 0))
      assert(Rmm.getTotalBytesAllocated == allocatedBefore)
    }
  }

  test("close input batch and row projection when metadata projection fails") {
    val invalidMetadataSchema = new StructType().add("_missing", LongType)
    val projs = ReplaceDataProjections(
      ProjectingInternalRow(rowSchema, Seq(1, 2)),
      Some(ProjectingInternalRow(invalidMetadataSchema, Seq(99))))
    val allocatedBefore = Rmm.getTotalBytesAllocated
    val batch = buildBatch()
    val inputColumns = GpuColumnVector.extractBases(batch)
    assert(Rmm.getTotalBytesAllocated > allocatedBefore)

    intercept[IndexOutOfBoundsException] {
      new ReplaceTask(projs).writeBatch(new RecordingWriter, batch)
    }

    assert(inputColumns.forall(_.getRefCount == 0))
    assert(Rmm.getTotalBytesAllocated == allocatedBefore)
  }
}
