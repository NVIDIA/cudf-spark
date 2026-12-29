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

package com.databricks.sql.transaction.tahoe.rapids

import scala.collection.mutable

import ai.rapids.cudf.HostColumnVector
import com.databricks.sql.transaction.tahoe.OptimisticTransaction
import com.databricks.sql.transaction.tahoe.actions.{AddFile, FileAction, RemoveFile}
import com.databricks.sql.transaction.tahoe.commands.{
  DeletionVectorBitmapGenerator,
  DeletionVectorResult,
  DMLWithDeletionVectorsHelper,
  TouchedFileWithDV
}
import com.databricks.sql.transaction.tahoe.deletionvectors.{RoaringBitmapArray,
  RoaringBitmapArrayFormat}
import com.databricks.sql.transaction.tahoe.util.{Utils => DeltaUtils}
import com.nvidia.spark.rapids.{GpuColumnarToRowExec, GpuColumnVector, GpuExec, GpuSemaphore}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path

import org.apache.spark.TaskContext
import org.apache.spark.paths.SparkPath
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.{Column, DataFrame, Encoder, SparkSession}
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{AttributeReference, PythonUDF, SubqueryExpression}
import org.apache.spark.sql.catalyst.plans.logical.LocalRelation
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.SQLExecution
import org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanExec
import org.apache.spark.sql.functions.{broadcast, col, input_file_name, lit, raise_error, when}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.nvidia.DFUDFShims
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims
import org.apache.spark.sql.types.{LongType, StringType}
import org.apache.spark.unsafe.types.UTF8String

private[rapids] object GpuDeletionVectorBitmapGenerator {
  private val TargetFilesPerBitmapPartition = 64
  private val FilePathColumn = "__delta_gpu_dv_file_path"
  private val FileIdColumn = "__delta_gpu_dv_file_id"
  private val RowIndexColumn = "__delta_gpu_dv_row_index"
  private val DvDataClassName =
    "com.databricks.sql.transaction.tahoe.commands.DeletionVectorData"
  private val DvWriterClassName =
    "com.databricks.sql.transaction.tahoe.commands.DeletionVectorWriter$"

  private def isolatedSession(spark: SparkSession): SparkSession = {
    val isolated = spark.newSession()
    spark.sessionState.conf.getAllConfs.foreach { case (key, value) =>
      isolated.sessionState.conf.setConfString(key, value)
    }
    isolated
  }

  // DBR's DeletionVectorData signature references a Scala 2.12-only Sizing trait in some
  // compile jars. Resolve this private API at runtime so the Scala 2.13 compiler need not load it.
  private def dvDataEncoder: Encoder[AnyRef] =
    Class.forName(DvDataClassName).getMethod("encoder").invoke(null)
      .asInstanceOf[Encoder[AnyRef]]

  private def newDvData(path: String, existingDv: Option[String], bitmap: Array[Byte],
      cardinality: Long): AnyRef = {
    val constructor = Class.forName(DvDataClassName).getConstructor(
      classOf[String], classOf[Option[_]], classOf[Array[Byte]], java.lang.Long.TYPE)
    constructor.newInstance(path, existingDv, bitmap, Long.box(cardinality))
  }

  private def dvWriter(spark: SparkSession, conf: Configuration, dataPath: Path,
      prefixLength: Int): Iterator[AnyRef] => Iterator[DeletionVectorResult] = {
    val writerClass = Class.forName(DvWriterClassName)
    val module = writerClass.getField("MODULE$").get(null)
    writerClass.getMethod("createMapperToStoreDeletionVectors", classOf[SparkSession],
      classOf[Configuration], classOf[Path], java.lang.Integer.TYPE)
      .invoke(module, spark, conf, dataPath, Int.box(prefixLength))
      .asInstanceOf[Iterator[AnyRef] => Iterator[DeletionVectorResult]]
  }

  private class PartialBitmap {
    private val bitmap = new RoaringBitmapArray()
    private var rangeStart = -1L
    private var rangeEnd = -1L

    private def flushRange(): Unit = {
      if (rangeStart >= 0) {
        if (rangeStart == rangeEnd) {
          bitmap.add(rangeStart)
        } else {
          bitmap.addRange(rangeStart to rangeEnd)
        }
        rangeStart = -1L
      }
    }

    def add(index: Long): Unit = {
      require(index >= 0, s"Invalid DML physical row index: $index")
      // NumericRange has an Int-sized length, so split exceptionally long consecutive runs.
      if (rangeStart < 0) {
        rangeStart = index
        rangeEnd = index
      } else if (rangeEnd != Long.MaxValue && index == rangeEnd + 1 &&
          rangeEnd - rangeStart < Int.MaxValue - 1) {
        rangeEnd = index
      } else {
        flushRange()
        rangeStart = index
        rangeEnd = index
      }
    }

    def toBytes: Array[Byte] = {
      flushRange()
      bitmap.runOptimize()
      bitmap.serializeAsByteArray(RoaringBitmapArrayFormat.Portable)
    }
  }

  /**
   * The candidate files of a DML, indexed by a small file ID: the URL-encoded path that
   * input_file_name() returns for the file, its key in the candidate-file map, and its current
   * deletion vector, when the table's DVs are readable.
   */
  case class CandidateFiles(
      encodedPaths: Array[String],
      paths: Array[String],
      existingDvs: Array[Option[String]]) {
    def size: Int = paths.length
  }

  def candidateFiles(
      nameToAddFileMap: Map[String, AddFile],
      hasReadableDVs: Boolean): CandidateFiles = {
    val sorted = nameToAddFileMap.toSeq.sortBy(_._1)
    val encodedPaths = sorted.map { case (path, _) =>
      // Match the encoded file-path key used by Delta's existing-DV lookup join.
      SparkPath.fromPath(new Path(path)).urlEncoded
    }.toArray
    require(encodedPaths.distinct.length == encodedPaths.length,
      "Different DML candidate files have the same encoded scan path")
    CandidateFiles(
      encodedPaths,
      sorted.map(_._1).toArray,
      sorted.map { case (_, add) =>
        if (hasReadableDVs) Option(add.deletionVector).map(_.serializeToBase64()) else None
      }.toArray)
  }

  /**
   * A local relation from the encoded file path that input_file_name() returns to the file ID.
   * Keeping it local avoids scanning an ExternalRDD on the broadcast side of a join.
   */
  def fileIdLookup(
      spark: SparkSession,
      files: CandidateFiles,
      pathColumnName: String,
      idColumnName: String): DataFrame = {
    val filePathAttr = AttributeReference(pathColumnName, StringType, nullable = false)()
    val fileIdAttr = AttributeReference(idColumnName, LongType, nullable = false)()
    val rows = files.encodedPaths.indices.map { id =>
      InternalRow(UTF8String.fromString(files.encodedPaths(id)), id.toLong)
    }
    TrampolineConnectShims.createDataFrame(
      spark.asInstanceOf[TrampolineConnectShims.SparkSession],
      LocalRelation(Seq(filePathAttr, fileIdAttr), rows))
  }

  /**
   * Partitions for the shuffle that combines the partial bitmaps of each file: avoid hundreds of
   * near-empty reduce tasks while keeping enough parallelism to persist larger sets of DVs.
   */
  private def bitmapPartitions(spark: SparkSession, fileCount: Int): Int = {
    val filePartitions = math.ceil(fileCount.toDouble / TargetFilesPerBitmapPartition).toInt
    math.min(spark.sessionState.conf.numShufflePartitions,
      math.max(spark.sparkContext.defaultParallelism, filePartitions))
  }

  /** The kinds of rows of the MERGE discovery join (see buildMergeFileMatches). */
  object MergeRowKind {
    /** A (source row, target row) pair that takes no WHEN MATCHED action. */
    final val PairWithoutAction = 0
    /** A (source row, target row) pair that takes a WHEN MATCHED action. */
    final val PairWithAction = 1
    /** A target row without a source match that a WHEN NOT MATCHED BY SOURCE clause modifies. */
    final val TargetOnlyWithAction = 2
  }

  /**
   * What the MERGE discovery join found in one target file.
   *
   * @param fileId the file's index in the MERGE's CandidateFiles
   * @param matchedPairs number of joined (source row, target row) pairs
   * @param effectivePairs number of those pairs that take a WHEN MATCHED action
   * @param matchedRows number of distinct target rows in any pair
   * @param effectiveRows number of distinct target rows in an effective pair
   * @param modifiedRows number of target rows that the MERGE updates or deletes: the rows in an
   *                     effective pair and the rows without a source match that a WHEN NOT
   *                     MATCHED BY SOURCE clause modifies; the file's deletion vector marks each
   *                     of them
   * @param modifiedRowsBitmap the row indexes of the modified rows, as a portable
   *                           RoaringBitmapArray; null when there are none
   */
  case class MergeFileMatches(
      fileId: Int,
      matchedPairs: Long,
      effectivePairs: Long,
      matchedRows: Long,
      effectiveRows: Long,
      modifiedRows: Long,
      modifiedRowsBitmap: Array[Byte])

  /**
   * What one task saw of one file in the MERGE discovery join: the matched and the effective pair
   * counts, and the serialized partial bitmaps of the target rows in an effective pair, in another
   * pair, and without a source match that a WHEN NOT MATCHED BY SOURCE clause modifies (each null
   * when there are none). It is a tuple, not a case class, because it is shuffled: Spark's Kryo
   * setup registers the tuples, so Kryo neither writes a class name in every record nor fails
   * under spark.kryo.registrationRequired.
   */
  private type PartialFileMatches = (Long, Long, Array[Byte], Array[Byte], Array[Byte])

  /** The rows of the discovery join that one task saw for one file. */
  private class FileMatchBuilder {
    private var matchedPairs = 0L
    private var effectivePairs = 0L
    // Each bitmap is allocated with its first row.
    // Target rows in a pair that takes a WHEN MATCHED action.
    private var effectiveRows: PartialBitmap = _
    // Target rows in a pair that takes no WHEN MATCHED action.
    private var otherRows: PartialBitmap = _
    // Target rows without a source match that a WHEN NOT MATCHED BY SOURCE clause modifies.
    private var targetOnlyRows: PartialBitmap = _

    def add(rowIndex: Long, kind: Int): Unit = kind match {
      case MergeRowKind.PairWithAction =>
        matchedPairs += 1
        effectivePairs += 1
        if (effectiveRows == null) {
          effectiveRows = new PartialBitmap()
        }
        effectiveRows.add(rowIndex)
      case MergeRowKind.PairWithoutAction =>
        matchedPairs += 1
        if (otherRows == null) {
          otherRows = new PartialBitmap()
        }
        otherRows.add(rowIndex)
      case MergeRowKind.TargetOnlyWithAction =>
        if (targetOnlyRows == null) {
          targetOnlyRows = new PartialBitmap()
        }
        targetOnlyRows.add(rowIndex)
      case _ =>
        throw new IllegalStateException(s"Invalid MERGE discovery row kind: $kind")
    }

    def result: PartialFileMatches = (
      matchedPairs,
      effectivePairs,
      if (effectiveRows != null) effectiveRows.toBytes else null,
      if (otherRows != null) otherRows.toBytes else null,
      if (targetOnlyRows != null) targetOnlyRows.toBytes else null)
  }

  /**
   * Builds, from the MERGE discovery join, the pair counts of every file with a joined row and the
   * bitmap of its target rows that the MERGE updates or deletes.
   *
   * `joinedRows` has one row per joined pair, and one per target row without a source match that
   * a WHEN NOT MATCHED BY SOURCE clause modifies: the file ID (long), the target row's physical
   * row index (long) and the row's kind (int, one of MergeRowKind). Each task builds small
   * partial bitmaps per file; one shuffle combines them per file. The counts are exact sums over
   * the pairs and the row counts are cardinalities of the combined bitmaps, so they do not depend
   * on how the join distributed the rows over tasks.
   */
  def buildMergeFileMatches(
      spark: SparkSession,
      joinedRows: RDD[InternalRow],
      files: CandidateFiles): RDD[MergeFileMatches] = {
    val fileCount = files.size
    val partials = joinedRows.mapPartitions { rows =>
      val builders = mutable.HashMap.empty[Int, FileMatchBuilder]
      rows.foreach { row =>
        if (row.isNullAt(0)) {
          throw new IllegalStateException(
            "A MERGE target file was absent from the candidate-file map")
        }
        if (row.isNullAt(1)) {
          throw new IllegalStateException("The MERGE target scan did not produce physical " +
            "row indexes, so it must run on the GPU")
        }
        val fileId = row.getLong(0)
        require(fileId >= 0 && fileId < fileCount, s"Invalid MERGE file ID: $fileId")
        if (row.isNullAt(2)) {
          throw new IllegalStateException("A MERGE discovery row has no kind")
        }
        builders.getOrElseUpdate(fileId.toInt, new FileMatchBuilder())
          .add(row.getLong(1), row.getInt(2))
      }
      builders.iterator.map { case (fileId, builder) => fileId -> builder.result }
    }
    partials.groupByKey(bitmapPartitions(spark, fileCount)).map { case (fileId, parts) =>
      var matchedPairs = 0L
      var effectivePairs = 0L
      val effective = new RoaringBitmapArray()
      var other: RoaringBitmapArray = null
      var targetOnly: RoaringBitmapArray = null
      parts.foreach {
        case (partPairs, partEffectivePairs, effectiveBits, otherBits, targetOnlyBits) =>
          matchedPairs += partPairs
          effectivePairs += partEffectivePairs
          if (effectiveBits != null) {
            orInto(effective, effectiveBits)
          }
          if (otherBits != null) {
            if (other == null) {
              other = new RoaringBitmapArray()
            }
            orInto(other, otherBits)
          }
          if (targetOnlyBits != null) {
            if (targetOnly == null) {
              targetOnly = new RoaringBitmapArray()
            }
            orInto(targetOnly, targetOnlyBits)
          }
      }
      val effectiveRows = effective.cardinality
      val matchedRows = if (other == null) {
        effectiveRows
      } else {
        other.or(effective)
        other.cardinality
      }
      val modified = if (targetOnly == null) {
        effective
      } else {
        targetOnly.or(effective)
        targetOnly
      }
      val modifiedRows = modified.cardinality
      val bitmap = if (modifiedRows > 0) {
        modified.runOptimize()
        modified.serializeAsByteArray(RoaringBitmapArrayFormat.Portable)
      } else {
        null
      }
      MergeFileMatches(fileId, matchedPairs, effectivePairs, matchedRows, effectiveRows,
        modifiedRows, bitmap)
    }
  }

  /**
   * Persists the deletion vectors that MERGE discovery built for the files with modified rows,
   * `dvFileIds`, and returns those files with their new DVs. DBR's writer merges each file's
   * existing DV.
   */
  def writeMergeDeletionVectors(
      spark: SparkSession,
      txn: OptimisticTransaction,
      matches: RDD[MergeFileMatches],
      files: CandidateFiles,
      dvFileIds: Seq[Int],
      nameToAddFileMap: Map[String, AddFile]): Seq[TouchedFileWithDV] = {
    // findFilesWithMatchingRows parses each result's path as a URI, so the DV data carries the
    // encoded path, as Delta's own bitmap generator does with input_file_name(). The tasks get
    // the paths and DVs of these files only, not of every candidate.
    val dvFiles = dvFileIds.map(id => id -> (files.encodedPaths(id), files.existingDvs(id))).toMap
    val rowIndexData = matches.filter(_.modifiedRows > 0).map { m =>
      // Only a recomputation that read a different source can find modified rows in a file
      // that discovery did not.
      val (encodedPath, existingDv) = dvFiles.getOrElse(m.fileId,
        throw new IllegalStateException("The MERGE source changed while its deletion vectors " +
          "were recomputed. Make the source deterministic or materialize it."))
      newDvData(encodedPath, existingDv, m.modifiedRowsBitmap, m.modifiedRows)
    }
    // The writer turns the plugin off in the session it gets, so give it a copy of the
    // command's session: queries other threads plan in that session meanwhile keep the plugin.
    val storedResults = storeDeletionVectors(isolatedSession(spark), txn, rowIndexData)
    DMLWithDeletionVectorsHelper.findFilesWithMatchingRows(txn, nameToAddFileMap, storedResults)
  }

  /** ORs a partial bitmap, serialized by PartialBitmap.toBytes, into `bitmap`. */
  private def orInto(bitmap: RoaringBitmapArray, bytes: Array[Byte]): Unit =
    bitmap.or(RoaringBitmapArray.readFrom(bytes))

  /**
   * Writes the deletion vectors in `rowIndexData` (DBR's DV data objects, see newDvData) with
   * DBR's writer and returns what it stored. The writer is DBR's function over those JVM objects,
   * which has no GPU version, so it is planned with the plugin off in `isolatedSpark`. That must
   * be a session no other query uses, such as one from isolatedSession.
   */
  private def storeDeletionVectors(
      isolatedSpark: SparkSession,
      txn: OptimisticTransaction,
      rowIndexData: RDD[AnyRef]): Seq[DeletionVectorResult] = {
    val prefixLength = DeltaUtils.getRandomPrefixLength(txn.metadata)
    GpuDeltaCpuFallback.withRapidsDisabled(isolatedSpark) {
      isolatedSpark.createDataset(rowIndexData)(dvDataEncoder)
        .mapPartitions(dvWriter(isolatedSpark, txn.deltaLog.newDeltaHadoopConf(),
          txn.deltaLog.dataPath, prefixLength))(DeletionVectorResult.encoder)
        .collect().toSeq
    }
  }

  /**
   * input_file_name() reflects the file of the batch being processed. Python UDFs may merge batches
   * from different files and subqueries may plan as shuffled joins, so conditions containing them
   * must be evaluated after the file path has been attached to each row.
   */
  private def canFilterBeforeFileName(condition: Column): Boolean = {
    DFUDFShims.columnToExpr(condition).find {
      case _: PythonUDF | _: SubqueryExpression => true
      case _ => false
    }.isEmpty
  }

  /**
   * DELETE and UPDATE keep their predicates and file-ID lookup columnar on GPU. Each scan task
   * copies only matched file IDs and row indexes to host and builds compact partial bitmaps before
   * the shuffle.
   * DBR's writer still merges any old DV and persists the replacement DV.
   */
  def findTouchedFilesWithGpuBitmap(
      spark: SparkSession,
      txn: OptimisticTransaction,
      hasReadableDVs: Boolean,
      targetScan: GpuTargetScan,
      condition: Column,
      nameToAddFileMap: Map[String, AddFile]): Seq[TouchedFileWithDV] = {
    // This scan's broadcast join must be planned without AQE. A thread-local SQLConf override
    // does not control QueryExecution's session-owned planner on DBR, so use an isolated session.
    val scanSpark = isolatedSession(spark)
    scanSpark.sessionState.conf.setConf(SQLConf.ADAPTIVE_EXECUTION_ENABLED, false)
    val files = candidateFiles(nameToAddFileMap, hasReadableDVs)
    val fileIds = fileIdLookup(scanSpark, files, FilePathColumn, FileIdColumn)

    val filteredTargetDf = if (canFilterBeforeFileName(condition)) {
      // Keep the predicate below input_file_name(), whose non-deterministic projection otherwise
      // prevents Spark from pushing the predicate into the Parquet scan.
      targetScan.dataFrameWithoutFilePath.filter(condition)
        .withColumn(targetScan.filePathColumnName, input_file_name())
    } else {
      targetScan.dataFrame.filter(condition)
    }
    val gpuTargetDf = DMLWithDeletionVectorsHelperShims.withGpuExecutionContext(
      scanSpark, filteredTargetDf)
    val matchedRows = gpuTargetDf
      .select(col(targetScan.filePathColumnName).as(FilePathColumn),
        targetScan.rowIndexColumn.as(RowIndexColumn))
      .join(broadcast(fileIds), Seq(FilePathColumn), "left_outer")
      .select(col(FileIdColumn), col(RowIndexColumn))
    def gpuColumnarPlan(plan: SparkPlan): Option[GpuExec] = plan match {
      case adaptive: AdaptiveSparkPlanExec => gpuColumnarPlan(adaptive.executedPlan)
      case GpuColumnarToRowExec(child, _) => gpuColumnarPlan(child)
      case gpu: GpuExec if gpu.supportsColumnar => Some(gpu)
      case _ => None
    }
    val queryExecution = matchedRows.queryExecution
    val columnarPlan = gpuColumnarPlan(queryExecution.executedPlan)

    columnarPlan match {
      case Some(plan) =>
        val storedResults = SQLExecution.withNewExecutionId(
          queryExecution, Some("DML partial deletion vectors")) {
          val fileCount = files.size
          val partialBitmaps = plan.executeColumnar().mapPartitions { batches =>
            val bitmaps = mutable.HashMap.empty[Long, PartialBitmap]
            batches.foreach { batch =>
              var hostColumns = Array.empty[HostColumnVector]
              val rowCount = try {
                withResource(batch) { gpuBatch =>
                  val columns = GpuColumnVector.extractBases(gpuBatch)
                  require(columns.length == 2,
                    "DML bitmap scan must return file ID and row index")
                  hostColumns = columns.safeMap(_.copyToHost())
                  gpuBatch.numRows()
                }
              } catch {
                case t: Throwable =>
                  hostColumns.safeClose(t)
                  throw t
              }
              // Only host columns remain when another task can acquire the GPU semaphore.
              withResource(hostColumns) { copiedColumns =>
                GpuSemaphore.releaseIfNecessary(TaskContext.get())
                val ids = copiedColumns(0)
                val indexes = copiedColumns(1)
                for (row <- 0 until rowCount) {
                  require(!ids.isNull(row),
                    "A matched DML file was absent from the candidate-file map")
                  require(!indexes.isNull(row),
                    "The DML scan produced a null physical row index")
                  val fileId = ids.getLong(row)
                  require(fileId >= 0 && fileId < fileCount,
                    s"Invalid DML file ID: $fileId")
                  bitmaps.getOrElseUpdate(fileId, new PartialBitmap()).add(
                    indexes.getLong(row))
                }
              }
            }
            bitmaps.iterator.map { case (fileId, bitmap) => fileId -> bitmap.toBytes }
          }
          val paths = files.paths
          val existingDvs = files.existingDvs
          // The shuffle carries one compact bitmap per touched file, not the matched rows.
          val rowIndexData = partialBitmaps.groupByKey(bitmapPartitions(spark, fileCount))
            .map { case (fileId, parts) =>
              val bitmap = new RoaringBitmapArray()
              parts.foreach(orInto(bitmap, _))
              bitmap.runOptimize()
              newDvData(paths(fileId.toInt), existingDvs(fileId.toInt),
                bitmap.serializeAsByteArray(RoaringBitmapArrayFormat.Portable),
                bitmap.cardinality)
            }
          storeDeletionVectors(scanSpark, txn, rowIndexData)
        }
        DMLWithDeletionVectorsHelper.findFilesWithMatchingRows(
          txn, nameToAddFileMap, storedResults)
      case None =>
        findTouchedFiles(spark, txn, hasReadableDVs, targetScan,
          nameToAddFileMap.values.toSeq, condition, nameToAddFileMap)
    }
  }

  /**
   * Finds candidate files containing matching rows and writes replacement deletion vectors.
   * Scanning and predicate evaluation remain GPU-eligible; DBR's native bitmap helper performs
   * the compact bitmap construction and DV persistence.
   */
  def findTouchedFiles(
      spark: SparkSession,
      txn: OptimisticTransaction,
      hasReadableDVs: Boolean,
      targetScan: GpuTargetScan,
      candidateFiles: Seq[AddFile],
      condition: Column,
      nameToAddFileMap: Map[String, AddFile]): Seq[TouchedFileWithDV] = {
    val gpuTargetDf = DMLWithDeletionVectorsHelperShims.withGpuExecutionContext(
      spark, targetScan.dataFrame)
    val candidatesHaveDVs =
      hasReadableDVs && candidateFiles.exists(_.deletionVector != null)
    // Every row reaching the condition comes from the target scan. Only the GPU reader fills the
    // row index, and DBR's bitmap aggregation silently skips null indexes, which would leave
    // matched rows undeleted. Fail instead of writing a wrong result.
    val guardedCondition = when(targetScan.rowIndexColumn.isNull,
      raise_error(lit("The DML target scan did not produce physical row indexes, so it must " +
        "run on the GPU"))).otherwise(condition)
    val storedResults = DeletionVectorBitmapGenerator
      .buildRowIndexSetsForFilesMatchingCondition(
        spark,
        txn,
        candidatesHaveDVs,
        gpuTargetDf,
        candidateFiles,
        DFUDFShims.columnToExpr(guardedCondition),
        Some(targetScan.filePathColumn),
        Some(targetScan.rowIndexColumn))

    DMLWithDeletionVectorsHelper.findFilesWithMatchingRows(
      txn, nameToAddFileMap, storedResults)
  }

  def processUnmodifiedData(
      spark: SparkSession,
      touchedFiles: Seq[TouchedFileWithDV],
      txn: OptimisticTransaction): (Seq[FileAction], Map[String, Long]) = {
    // This helper works on file actions and snapshot statistics, not table rows. Keeping its
    // metadata joins on CPU avoids GPU broadcasts/transfers and CPU JSON bridges for small
    // driver-originated datasets. Bitmap generation above and subsequent DML remain GPU-enabled.
    // The snapshot's DataFrames are bound to the command's session, so RAPIDS must be disabled
    // there; an isolated session would not stop those joins from being planned on the GPU.
    val (actions, metrics) = GpuDeltaCpuFallback.withRapidsDisabled(spark) {
      DMLProcessUnmodifiedDataShim.processUnmodifiedData(spark, touchedFiles, txn)
    }
    // DBR rehydrates the replacement AddFile stats from the snapshot, but the paired RemoveFile
    // can retain the numRecords-only stats from the data-skipping candidate. Both actions describe
    // the same logical file state, so carry DBR's native wide-bound stats onto the remove action.
    val addStatsByPath = actions.collect {
      case add: AddFile if add.stats != null => add.path -> add.stats
    }.toMap
    val actionsWithStats = actions.map {
      case remove: RemoveFile if addStatsByPath.contains(remove.path) =>
        remove.copy(stats = addStatsByPath(remove.path))
      case action => action
    }
    (actionsWithStats, metrics)
  }
}
