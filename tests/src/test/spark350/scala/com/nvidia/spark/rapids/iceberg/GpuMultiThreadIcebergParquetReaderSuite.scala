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
{"spark":["350"],"carryForward":"sameMinor"}
{"spark":["400","411"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.iceberg

import java.nio.file.Files
import java.util.{HashMap => JHashMap}
import java.util.concurrent.CompletableFuture

import com.nvidia.spark.rapids.{CombineConf, GpuColumnVector, GpuMetric, GpuSemaphore,
  LocalGpuMetric, NoopMetric, PerfIO, PerfIOConf, RmmSparkRetrySuiteBase, ThreadPoolConfBuilder}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.fileio.iceberg.IcebergFileIO
import com.nvidia.spark.rapids.iceberg.parquet._
import com.nvidia.spark.rapids.parquet.HostMemoryEmptyMetaData
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.{FileUtil, Path}
import org.apache.iceberg.{MetadataColumns, PartitionSpec, Schema}
import org.apache.iceberg.hadoop.HadoopFileIO
import org.apache.iceberg.types.Types
import org.apache.parquet.example.data.simple.SimpleGroupFactory
import org.apache.parquet.hadoop.example.ExampleParquetWriter
import org.apache.parquet.schema.{MessageType, Types => ParquetTypes}
import org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName.INT64
import org.scalatest.BeforeAndAfterAll

import org.apache.spark.SparkConf
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.unsafe.types.UTF8String

class GpuMultiThreadIcebergParquetReaderSuite
  extends RmmSparkRetrySuiteBase with BeforeAndAfterAll {
  override def beforeAll(): Unit = {
    super.beforeAll()
    PerfIO.initS3Client(PerfIOConf(new SparkConf()))
  }

  override def afterAll(): Unit = {
    try {
      PerfIO.shutdownS3Client()
    } finally {
      super.afterAll()
    }
  }

  private val partitionFieldId = 1
  private val payloadFieldId = 2
  private val parquetSchema: MessageType = ParquetTypes.buildMessage()
    .optional(INT64).id(payloadFieldId).named("b").named("test")

  private def writeFile(path: Path, numRows: Int, conf: Configuration): Unit = {
    val groups = new SimpleGroupFactory(parquetSchema)
    withResource(ExampleParquetWriter.builder(path).withConf(conf).withType(parquetSchema)
        .build()) { writer =>
      (0 until numRows).foreach { value =>
        writer.write(groups.newGroup().append("b", value.toLong))
      }
    }
  }

  private val defaultColumnBytes = 1L << 20
  for ((sameConstants, metadataColumns) <- Seq(
      (false, false), (true, false), (false, true), (true, true))) {
    test(s"actual Iceberg reader combines files with differing partition and metadata " +
        s"constants: sameConstants=$sameConstants, metadataColumns=$metadataColumns") {
      val dir = Files.createTempDirectory("iceberg-metadata-combine")
      val taskContext = new MockTaskContext(1, 0)
      TrampolineUtil.setTaskContext(taskContext)
      try {
        val hadoopConf = new Configuration()
        val firstRows = 2
        val secondRows = 3
        val paths = Seq(new Path(dir.resolve("first.parquet").toUri),
          new Path(dir.resolve("second.parquet").toUri))
        writeFile(paths.head, firstRows, hadoopConf)
        writeFile(paths(1), secondRows, hadoopConf)

        withResource(new HadoopFileIO(hadoopConf)) { fileIO =>
          val rapidsFileIO = new IcebergFileIO(fileIO)
          val files = paths.map(path =>
            IcebergPartitionedFile(rapidsFileIO.newInputFile(path.toString)))
          val firstConstant = 10L
          val secondConstant = if (sameConstants) firstConstant else 20L
          val constants = files.zip(Seq(firstConstant, secondConstant)).toMap
          val tablePartType =
            Types.StructType.of(Types.NestedField.optional(1000, "p", Types.StringType.get()))
          val expectedSchema = if (metadataColumns) {
            new Schema(
              Types.NestedField.required(MetadataColumns.PARTITION_COLUMN_ID, "_partition",
                tablePartType),
              MetadataColumns.SPEC_ID,
              Types.NestedField.optional(7, "missing", Types.StringType.get()))
          } else {
            new Schema(Types.NestedField.optional(partitionFieldId, "a", Types.LongType.get()))
          }
          val partitionSpec = if (metadataColumns) {
            PartitionSpec.unpartitioned()
          } else {
            PartitionSpec.builderFor(expectedSchema).identity("a").build()
          }
          val partProjection = IcebergPartitionProjection.create(
            expectedSchema, Seq(partitionSpec))
          val conf = GpuIcebergParquetReaderConf(
            caseSensitive = true,
            hadoopConf,
            maxBatchSizeRows = 1000,
            maxBatchSizeBytes = 1L << 20,
            targetBatchSizeBytes = 1L << 20,
            maxGpuColumnSizeBytes = defaultColumnBytes,
            useChunkedReader = false,
            maxChunkedReaderMemoryUsageSizeBytes = 0,
            skipReadEstimate = true,
            parquetDebugDumpPrefix = None,
            parquetDebugDumpAlways = false,
            metrics = Map.empty,
            threadConf = MultiThread(
              new ThreadPoolConfBuilder(1, true, 1L << 20, 10000L, false),
              maxNumFilesProcessed = files.size,
              CombineConf(1L << 20, 0),
              disableCombining = false,
              hasFilePathMetadata = false,
              hasRowPositionMetadata = false),
            expectedSchema,
            nameMapping = None,
            validateDeletionVectorCrc = false,
            dictionaryHeaderReadBytes = 4096,
            dictionaryMaxInitialReadBytes = 8 << 20,
            dictionaryMaxPageBytes = 16 << 20,
            partitionProjection = partProjection)

          withResource(new GpuMultiThreadIcebergParquetReader(
              rapidsFileIO, files, file => {
                val values = new JHashMap[Integer, Any]()
                if (metadataColumns) {
                  val firstPartition = constants(file) == firstConstant
                  val partitionValue = if (firstPartition) "aa" else "bbbb"
                  values.put(MetadataColumns.PARTITION_COLUMN_ID,
                    InternalRow(UTF8String.fromString(partitionValue)))
                  values.put(MetadataColumns.SPEC_ID.fieldId(), if (firstPartition) 0 else 1)
                } else {
                  values.put(partitionFieldId, constants(file))
                }
                values
              }, _ => None, _ => None, conf)) { icebergReader =>
            val reader = icebergReader.reader
            def readFile(index: Int) = {
              val runner = reader.getBatchRunner(taskContext,
                icebergReader.sparkPartitionedFiles(index), hadoopConf, Array.empty)
              // Finish each real worker before combining, independent of scheduling or wait time.
              CompletableFuture.supplyAsync(() => {
                try {
                  runner.call()
                } finally {
                  TrampolineUtil.unsetTaskContext()
                }
              }).get()
            }

            withResource(readFile(0)) { first =>
              withResource(first.data) { firstMeta =>
                withResource(readFile(1)) { second =>
                  withResource(second.data) { secondMeta =>
                    assert(firstMeta.isInstanceOf[HostMemoryEmptyMetaData])
                    assert(secondMeta.isInstanceOf[HostMemoryEmptyMetaData])
                    assert(firstMeta.memBuffersAndSizes.map(_.numRows).sum == firstRows)
                    assert(secondMeta.memBuffersAndSizes.map(_.numRows).sum == secondRows)
                    // `_spec_id` and `_partition` are partition values, so differing
                    // constants no longer split the files.
                    withResource(reader.combineHMBs(Array(firstMeta, secondMeta))) { combined =>
                      assert(combined.memBuffersAndSizes.map(_.numRows).sum ==
                        firstRows + secondRows)
                      // The retry-suite fixture owns the GPU; the mock task has no SparkEnv.
                      TrampolineUtil.unsetTaskContext()
                      val batchSizes = scala.collection.mutable.ArrayBuffer[Int]()
                      val actual = Seq(combined).flatMap { metadata =>
                        reader.readBatches(metadata).flatMap { batch =>
                          withResource(batch) { _ =>
                            batchSizes += batch.numRows()
                            withResource(batch.column(0).asInstanceOf[GpuColumnVector]
                                .copyToHost()) { column =>
                              if (metadataColumns) {
                                withResource(batch.column(1).asInstanceOf[GpuColumnVector]
                                    .copyToHost()) { specs =>
                                  withResource(batch.column(2).asInstanceOf[GpuColumnVector]
                                      .copyToHost()) { missing =>
                                    (0 until batch.numRows()).map { row =>
                                      assert(missing.getBase.isNull(row))
                                      val value = column.getBase.getChildColumnView(0)
                                        .getJavaString(row)
                                      (value, specs.getBase.getInt(row).toLong)
                                    }
                                  }
                                }
                              } else {
                                (0 until batch.numRows()).map { row =>
                                  ("", column.getBase.getLong(row))
                                }
                              }
                            }
                          }
                        }
                      }.toVector
                      val expected = if (metadataColumns) {
                        Vector.fill(firstRows)(("aa", 0L)) ++ Vector.fill(secondRows)(
                          (if (sameConstants) "aa" else "bbbb", if (sameConstants) 0L else 1L))
                      } else {
                        Vector.fill(firstRows)(("", firstConstant)) ++
                          Vector.fill(secondRows)(("", secondConstant))
                      }
                      assert(actual == expected)
                      assert(batchSizes.toSeq == Seq(firstRows + secondRows))
                    }
                  }
                }
              }
            }
          }
        }
      } finally {
        try {
          taskContext.markTaskComplete()
        } finally {
          TrampolineUtil.unsetTaskContext()
          FileUtil.fullyDelete(dir.toFile)
        }
      }
    }
  }

  for ((useCoalescing, partFirst) <- Seq(
      (true, false), (true, true), (false, false), (false, true))) {
    test(s"combines physical + synthesized identity-partition files with type promotion " +
        s"and prunes unprojected partition fields: coalescing=$useCoalescing, " +
        s"partFirst=$partFirst") {
      val dir = Files.createTempDirectory("iceberg-partition-combine")
      // GpuSemaphore.acquireIfNecessary (reached from the coalescing reader) needs a SparkEnv
      // when this suite runs in a fresh JVM, and SparkSession must be created before TaskContext.
      val sparkOpt = if (useCoalescing) {
        Some(SparkSession.builder
          .appName("GpuMultiThreadIcebergParquetReaderSuite")
          .master("local[1]")
          .getOrCreate())
      } else {
        None
      }
      val taskContext = new MockTaskContext(1, 0)
      TrampolineUtil.setTaskContext(taskContext)
      try {
        val hadoopConf = new Configuration()
        val rowCounts = Seq(2, 3, 4)
        // Int partition values promoted to LongType in expectedSchema, plus an unprojected
        // partition field (id=99) that must NOT be materialized in partitionSchema.
        val intPartValues = Seq(Int.box(2451545), null, Int.box(2451547))
        val paths = rowCounts.indices.map(i => new Path(dir.resolve(s"f$i.parquet").toUri))
        paths.zip(rowCounts).foreach { case (p, n) => writeFile(p, n, hadoopConf) }

        withResource(new HadoopFileIO(hadoopConf)) { fileIO =>
          val rapidsFileIO = new IcebergFileIO(fileIO)
          val files = paths.map(p => IcebergPartitionedFile(rapidsFileIO.newInputFile(p.toString)))
          val partValuesByFile = files.zip(intPartValues).toMap
          val partField = Types.NestedField.optional(partitionFieldId, "a", Types.LongType.get())
          val dataField = Types.NestedField.optional(payloadFieldId, "b", Types.LongType.get())
          val unprojectedPart = Types.NestedField.optional(99, "u", Types.StringType.get())
          val tableSchema = new Schema(partField, dataField, unprojectedPart)
          val tableSpec = PartitionSpec.builderFor(tableSchema)
            .identity("a")
            .identity("u")
            .build()
          val expectedSchema = if (partFirst) {
            new Schema(partField, dataField)
          } else {
            new Schema(dataField, partField)
          }
          val partProjection = IcebergPartitionProjection.create(
            expectedSchema, Seq(tableSpec))
          val poolBuilder = new ThreadPoolConfBuilder(2, true, 1L << 20, 10000L, false)
          val threadConf: ThreadConf = if (useCoalescing) {
            MultiFile(poolBuilder, hasFilePathMetadata = false, hasRowPositionMetadata = false)
          } else {
            MultiThread(
              poolBuilder,
              maxNumFilesProcessed = files.size,
              CombineConf(1L << 20, 5000),
              disableCombining = false,
              hasFilePathMetadata = false,
              hasRowPositionMetadata = false)
          }
          val combinedFilesMetric = new LocalGpuMetric()
          val combinedReadsMetric = new LocalGpuMetric()
          val conf = GpuIcebergParquetReaderConf(
            caseSensitive = true,
            hadoopConf,
            maxBatchSizeRows = 1000,
            maxBatchSizeBytes = 1L << 20,
            targetBatchSizeBytes = 1L << 20,
            maxGpuColumnSizeBytes = defaultColumnBytes,
            useChunkedReader = false,
            maxChunkedReaderMemoryUsageSizeBytes = 0,
            skipReadEstimate = true,
            parquetDebugDumpPrefix = None,
            parquetDebugDumpAlways = false,
            metrics = Map[String, GpuMetric](
              GpuMetric.NUM_COMBINED_FILES -> combinedFilesMetric,
              GpuMetric.NUM_COMBINED_READS -> combinedReadsMetric
            ).withDefaultValue(NoopMetric),
            threadConf = threadConf,
            expectedSchema = expectedSchema,
            nameMapping = None,
            validateDeletionVectorCrc = false,
            dictionaryHeaderReadBytes = 4096,
            dictionaryMaxInitialReadBytes = 8 << 20,
            dictionaryMaxPageBytes = 16 << 20,
            partitionProjection = partProjection)

          val constantsProvider: IcebergPartitionedFile => java.util.Map[Integer, _] = file => {
            val map = new JHashMap[Integer, Any]()
            map.put(partitionFieldId, partValuesByFile(file))
            map.put(99, UTF8String.fromString("unprojected-partition-col"))
            map
          }

          if (useCoalescing) {
            try {
              withResource(new GpuCoalescingIcebergParquetReader(
                  rapidsFileIO, files, constantsProvider, conf)) { coalescingReader =>
                val batches =
                  scala.collection.mutable.ArrayBuffer[(Int, Vector[(Option[Long], Long)])]()
                while (coalescingReader.hasNext) {
                  withResource(coalescingReader.next()) { batch =>
                    val partIdx = if (partFirst) 0 else 1
                    val dataIdx = if (partFirst) 1 else 0
                    withResource(batch.column(partIdx).asInstanceOf[GpuColumnVector].copyToHost()) {
                      partCol =>
                        withResource(
                          batch.column(dataIdx).asInstanceOf[GpuColumnVector].copyToHost()) {
                          dataCol =>
                            val rows = (0 until batch.numRows()).map { r =>
                              val p = if (partCol.isNullAt(r)) None else Some(partCol.getLong(r))
                              (p, dataCol.getLong(r))
                            }.toVector
                            batches += ((batch.numRows(), rows))
                        }
                    }
                  }
                }
                assert(batches.map(_._1).toSeq == Seq(rowCounts.sum))
                assert(combinedFilesMetric.value == files.size)
                assert(combinedReadsMetric.value == 1L)
                val expectedRows = rowCounts.zip(intPartValues).flatMap { case (n, partVal) =>
                  val pOpt = Option(partVal).map(_.longValue())
                  (0 until n).map(i => (pOpt, i.toLong))
                }.toVector
                assert(batches.flatMap(_._2).toVector == expectedRows)
              }
            } finally {
              GpuSemaphore.releaseIfNecessary(taskContext)
            }
          } else {
            withResource(new GpuMultiThreadIcebergParquetReader(
                rapidsFileIO, files, constantsProvider, _ => None, _ => None, conf)) { mtReader =>
              assert(mtReader.sparkPartitionedFiles.forall(_.partitionValues.numFields == 1))
              val reader = mtReader.reader
              val runnerResults = files.indices.map { idx =>
                val runner = reader.getBatchRunner(taskContext,
                  mtReader.sparkPartitionedFiles(idx), hadoopConf, Array.empty)
                CompletableFuture.supplyAsync(() => {
                  try {
                    runner.call()
                  } finally {
                    TrampolineUtil.unsetTaskContext()
                  }
                }).get()
              }
              try {
                val metas = runnerResults.map(_.data).toArray
                try {
                  withResource(reader.combineHMBs(metas)) { combined =>
                    assert(combined.memBuffersAndSizes.map(_.numRows).sum == rowCounts.sum)
                    TrampolineUtil.unsetTaskContext()
                    val batches = reader.readBatches(combined).map { batch =>
                      withResource(batch) { _ =>
                        val partIdx = if (partFirst) 0 else 1
                        val dataIdx = if (partFirst) 1 else 0
                        withResource(
                          batch.column(partIdx).asInstanceOf[GpuColumnVector].copyToHost()) {
                          partCol =>
                            withResource(
                              batch.column(dataIdx).asInstanceOf[GpuColumnVector].copyToHost()) {
                              dataCol =>
                                val rows = (0 until batch.numRows()).map { r =>
                                  val p =
                                    if (partCol.isNullAt(r)) None else Some(partCol.getLong(r))
                                  (p, dataCol.getLong(r))
                                }.toVector
                                (batch.numRows(), rows)
                            }
                        }
                      }
                    }.toVector
                    assert(batches.map(_._1) == Vector(rowCounts.sum))
                    val expectedRows = rowCounts.zip(intPartValues).flatMap { case (n, partVal) =>
                      val pOpt = Option(partVal).map(_.longValue())
                      (0 until n).map(i => (pOpt, i.toLong))
                    }.toVector
                    assert(batches.flatMap(_._2) == expectedRows)
                  }
                } finally {
                  metas.foreach(_.close())
                }
              } finally {
                runnerResults.foreach(_.close())
              }
            }
          }
        }
      } finally {
        try {
          taskContext.markTaskComplete()
        } finally {
          TrampolineUtil.unsetTaskContext()
          sparkOpt.foreach(_.stop())
          FileUtil.fullyDelete(dir.toFile)
        }
      }
    }
  }
}
