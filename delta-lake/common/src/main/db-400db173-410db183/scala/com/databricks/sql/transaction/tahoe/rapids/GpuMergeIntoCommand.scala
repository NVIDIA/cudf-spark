/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION.
 *
 * This file was derived from MergeIntoCommand.scala
 * in the Delta Lake project at https://github.com/delta-io/delta.
 *
 * Copyright (2021) The Delta Lake Project Authors.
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

import java.util.concurrent.TimeUnit

import scala.annotation.nowarn
import scala.collection.JavaConverters._
import scala.collection.mutable
import scala.util.control.NonFatal

import com.databricks.sql.transaction.tahoe._
import com.databricks.sql.transaction.tahoe.actions.{AddCDCFile, AddFile, FileAction}
import com.databricks.sql.transaction.tahoe.commands.{DeletionVectorUtils, DeltaCommand, TouchedFileWithDV}
import com.databricks.sql.transaction.tahoe.commands.merge.MergeIntoMaterializeSource
import com.databricks.sql.transaction.tahoe.files.{TahoeBatchFileIndex, TahoeFileIndex}
import com.databricks.sql.transaction.tahoe.schema.ImplicitMetadataOperation
import com.databricks.sql.transaction.tahoe.sources.DeltaSQLConf
import com.databricks.sql.transaction.tahoe.util.{AnalysisHelper, SetAccumulator}
import com.fasterxml.jackson.databind.annotation.JsonDeserialize
import com.nvidia.spark.rapids.{BaseExprMeta, GpuOverrides, RapidsConf}
import com.nvidia.spark.rapids.delta._
import com.nvidia.spark.rapids.delta.shims.UpdateCommandShims

import org.apache.spark.SparkContext
import org.apache.spark.rdd.RDD
import org.apache.spark.sql._
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.analysis.UnresolvedAttribute
import org.apache.spark.sql.catalyst.catalog.CatalogTable
import org.apache.spark.sql.catalyst.encoders.{ExpressionEncoder, RowEncoder}
import org.apache.spark.sql.catalyst.expressions.{Alias, And, Attribute, AttributeReference, AttributeSet, BasePredicate, CaseWhen, CreateNamedStruct, EqualNullSafe, Expression, If, IsNull, Literal, NamedExpression, Not, Or, PredicateHelper, UnsafeProjection}
import org.apache.spark.sql.catalyst.expressions.codegen.GeneratePredicate
import org.apache.spark.sql.catalyst.plans.logical.{DeltaMergeIntoClause, DeltaMergeIntoMatchedClause, DeltaMergeIntoMatchedDeleteClause, DeltaMergeIntoMatchedUpdateClause, DeltaMergeIntoNotMatchedBySourceClause, DeltaMergeIntoNotMatchedBySourceDeleteClause, DeltaMergeIntoNotMatchedBySourceUpdateClause, DeltaMergeIntoNotMatchedClause, LogicalPlan, Project}
import org.apache.spark.sql.catalyst.types.DataTypeUtils.toAttributes
import org.apache.spark.sql.catalyst.util.CaseInsensitiveMap
import org.apache.spark.sql.execution.SQLExecution
import org.apache.spark.sql.execution.command.LeafRunnableCommand
import org.apache.spark.sql.execution.datasources.LogicalRelation
import org.apache.spark.sql.execution.metric.{SQLMetric, SQLMetrics}
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions._
import org.apache.spark.sql.nvidia.DFUDFShims
import org.apache.spark.sql.types.{DataType, DataTypes, LongType, NullType, StringType, StructField, StructType}
import org.apache.spark.storage.StorageLevel

case class GpuMergeDataSizes(
    @JsonDeserialize(contentAs = classOf[java.lang.Long])
    rows: Option[Long] = None,
    @JsonDeserialize(contentAs = classOf[java.lang.Long])
    files: Option[Long] = None,
    @JsonDeserialize(contentAs = classOf[java.lang.Long])
    bytes: Option[Long] = None,
    @JsonDeserialize(contentAs = classOf[java.lang.Long])
    partitions: Option[Long] = None)

/**
 * Represents the state of a single merge clause:
 * - merge clause's (optional) predicate
 * - action type (insert, update, delete)
 * - action's expressions
 */
case class GpuMergeClauseStats(
    condition: Option[String],
    actionType: String,
    actionExpr: Seq[String])

object GpuMergeClauseStats {
  def apply(mergeClause: DeltaMergeIntoClause): GpuMergeClauseStats = {
    GpuMergeClauseStats(
      condition = mergeClause.condition.map(_.sql),
      mergeClause.clauseType.toLowerCase(),
      actionExpr = mergeClause.actions.map(_.sql))
  }
}

/** State for a GPU merge operation */
case class GpuMergeStats(
    // Merge condition expression
    conditionExpr: String,

    // Expressions used in old MERGE stats, now always Null
    updateConditionExpr: String,
    updateExprs: Seq[String],
    insertConditionExpr: String,
    insertExprs: Seq[String],
    deleteConditionExpr: String,

    // Newer expressions used in MERGE with any number of MATCHED/NOT MATCHED/NOT MATCHED BY SOURCE
    matchedStats: Seq[GpuMergeClauseStats],
    notMatchedStats: Seq[GpuMergeClauseStats],
    notMatchedBySourceStats: Seq[GpuMergeClauseStats],

    // Data sizes of source and target at different stages of processing
    source: GpuMergeDataSizes,
    targetBeforeSkipping: GpuMergeDataSizes,
    targetAfterSkipping: GpuMergeDataSizes,
    @JsonDeserialize(contentAs = classOf[java.lang.Long])
    sourceRowsInSecondScan: Option[Long],

    // Data change sizes
    targetFilesRemoved: Long,
    targetFilesAdded: Long,
    @JsonDeserialize(contentAs = classOf[java.lang.Long])
    targetChangeFilesAdded: Option[Long],
    @JsonDeserialize(contentAs = classOf[java.lang.Long])
    targetChangeFileBytes: Option[Long],
    @JsonDeserialize(contentAs = classOf[java.lang.Long])
    targetBytesRemoved: Option[Long],
    @JsonDeserialize(contentAs = classOf[java.lang.Long])
    targetBytesAdded: Option[Long],
    @JsonDeserialize(contentAs = classOf[java.lang.Long])
    targetPartitionsRemovedFrom: Option[Long],
    @JsonDeserialize(contentAs = classOf[java.lang.Long])
    targetPartitionsAddedTo: Option[Long],
    targetRowsCopied: Long,
    targetRowsUpdated: Long,
    targetRowsMatchedUpdated: Long,
    targetRowsNotMatchedBySourceUpdated: Long,
    targetRowsInserted: Long,
    targetRowsDeleted: Long,
    targetRowsMatchedDeleted: Long,
    targetRowsNotMatchedBySourceDeleted: Long,
    numTargetDeletionVectorsAdded: Long,
    numTargetDeletionVectorsRemoved: Long,
    numTargetDeletionVectorsUpdated: Long
)

object GpuMergeStats {

  /**
   * @param performedSecondSourceScan whether the write scanned the source a second time, so that
   *                                  `numSourceRowsInSecondScan` holds that scan's row count. The
   *                                  insert-only write and a skipped write do not, and the classic
   *                                  MERGE passes false where the optimizer may have removed that
   *                                  scan (see GpuMergeIntoCommand.runMerge). The low shuffle MERGE
   *                                  passes true whatever its write did, as before.
   */
  def fromMergeSQLMetrics(
      metrics: Map[String, SQLMetric],
      condition: Expression,
      matchedClauses: Seq[DeltaMergeIntoMatchedClause],
      notMatchedClauses: Seq[DeltaMergeIntoNotMatchedClause],
      notMatchedBySourceClauses: Seq[DeltaMergeIntoNotMatchedBySourceClause],
      isPartitioned: Boolean,
      performedSecondSourceScan: Boolean): GpuMergeStats = {

    def metricValueIfPartitioned(metricName: String): Option[Long] = {
      if (isPartitioned) Some(metrics(metricName).value) else None
    }

    GpuMergeStats(
      // Merge condition expression
      conditionExpr = condition.sql,

      // Newer expressions used in MERGE with any number of MATCHED/NOT MATCHED/
      // NOT MATCHED BY SOURCE
      matchedStats = matchedClauses.map(GpuMergeClauseStats(_)),
      notMatchedStats = notMatchedClauses.map(GpuMergeClauseStats(_)),
      notMatchedBySourceStats = notMatchedBySourceClauses.map(GpuMergeClauseStats(_)),

      // Data sizes of source and target at different stages of processing
      source = GpuMergeDataSizes(rows = Some(metrics("numSourceRows").value)),
      targetBeforeSkipping =
        GpuMergeDataSizes(
          files = Some(metrics("numTargetFilesBeforeSkipping").value),
          bytes = Some(metrics("numTargetBytesBeforeSkipping").value)),
      targetAfterSkipping =
        GpuMergeDataSizes(
          files = Some(metrics("numTargetFilesAfterSkipping").value),
          bytes = Some(metrics("numTargetBytesAfterSkipping").value),
          partitions = metricValueIfPartitioned("numTargetPartitionsAfterSkipping")),
      sourceRowsInSecondScan = if (performedSecondSourceScan) {
        metrics.get("numSourceRowsInSecondScan").map(_.value).filter(_ >= 0)
      } else {
        None
      },

      // Data change sizes
      targetFilesAdded = metrics("numTargetFilesAdded").value,
      targetChangeFilesAdded = metrics.get("numTargetChangeFilesAdded").map(_.value),
      targetChangeFileBytes = metrics.get("numTargetChangeFileBytes").map(_.value),
      targetFilesRemoved = metrics("numTargetFilesRemoved").value,
      targetBytesAdded = Some(metrics("numTargetBytesAdded").value),
      targetBytesRemoved = Some(metrics("numTargetBytesRemoved").value),
      targetPartitionsRemovedFrom = metricValueIfPartitioned("numTargetPartitionsRemovedFrom"),
      targetPartitionsAddedTo = metricValueIfPartitioned("numTargetPartitionsAddedTo"),
      targetRowsCopied = metrics("numTargetRowsCopied").value,
      targetRowsUpdated = metrics("numTargetRowsUpdated").value,
      targetRowsMatchedUpdated = metrics("numTargetRowsMatchedUpdated").value,
      targetRowsNotMatchedBySourceUpdated = metrics("numTargetRowsNotMatchedBySourceUpdated").value,
      targetRowsInserted = metrics("numTargetRowsInserted").value,
      targetRowsDeleted = metrics("numTargetRowsDeleted").value,
      targetRowsMatchedDeleted = metrics("numTargetRowsMatchedDeleted").value,
      targetRowsNotMatchedBySourceDeleted = metrics("numTargetRowsNotMatchedBySourceDeleted").value,
      numTargetDeletionVectorsAdded = metrics("numTargetDeletionVectorsAdded").value,
      numTargetDeletionVectorsRemoved = metrics("numTargetDeletionVectorsRemoved").value,
      numTargetDeletionVectorsUpdated = metrics("numTargetDeletionVectorsUpdated").value,

      // Deprecated fields
      updateConditionExpr = null,
      updateExprs = null,
      insertConditionExpr = null,
      insertExprs = null,
      deleteConditionExpr = null)
  }
}

/**
 * GPU version of Delta Lake's MergeIntoCommand.
 *
 * Performs a merge of a source query/table into a Delta table.
 *
 * Issues an error message when the ON search_condition of the MERGE statement can match
 * a single row from the target table with multiple rows of the source table-reference.
 *
 * Algorithm:
 *
 * Phase 1: Find the input files in target that are touched by the rows that satisfy
 *    the condition and verify that no two source rows match with the same target row.
 *    This is implemented as an inner-join using the given condition, or a right outer join
 *    with NOT MATCHED BY SOURCE clauses. See `findTouchedFiles` for more details.
 *
 * Phase 2: Read the touched files again and write new files with updated and/or inserted rows.
 *
 * Phase 3: Use the Delta protocol to atomically remove the touched files and add the new files.
 *
 * @param source                     Source data to merge from
 * @param target                     Target table to merge into
 * @param gpuDeltaLog                Delta log to use
 * @param condition                  Condition for a source row to match with a target row
 * @param matchedClauses             All info related to matched clauses.
 * @param notMatchedClauses          All info related to not matched clauses.
 * @param notMatchedBySourceClauses  All info related to not matched by source clauses.
 * @param migratedSchema             The final schema of the target - may be changed by schema
 *                                   evolution.
 */
case class GpuMergeIntoCommand(
    @transient source: LogicalPlan,
    @transient target: LogicalPlan,
    @transient catalogTable: Option[CatalogTable],
    @transient targetFileIndex: TahoeFileIndex,
    @transient gpuDeltaLog: GpuDeltaLog,
    condition: Expression,
    matchedClauses: Seq[DeltaMergeIntoMatchedClause],
    notMatchedClauses: Seq[DeltaMergeIntoNotMatchedClause],
    notMatchedBySourceClauses: Seq[DeltaMergeIntoNotMatchedBySourceClause],
    migratedSchema: Option[StructType],
    trackHighWaterMarks: Set[String] = Set.empty,
    schemaEvolutionEnabled: Boolean = false,
    snapshotAtAnalysis: Option[Snapshot] = None)(
    @transient val rapidsConf: RapidsConf)
    extends LeafRunnableCommand
    with DeltaCommand
    with PredicateHelper
    with AnalysisHelper
    with ImplicitMetadataOperation
    with MergeIntoMaterializeSource {

  import GpuMergeIntoCommand._

  import SQLMetrics._
  import com.databricks.sql.transaction.tahoe.commands.cdc.CDCReader._

  override val otherCopyArgs: Seq[AnyRef] = Seq(rapidsConf)

  override val canMergeSchema: Boolean = schemaEvolutionEnabled
  override val canOverwriteSchema: Boolean = false

  override val output: Seq[Attribute] = Seq(
    AttributeReference("num_affected_rows", LongType)(),
    AttributeReference("num_updated_rows", LongType)(),
    AttributeReference("num_deleted_rows", LongType)(),
    AttributeReference("num_inserted_rows", LongType)())

  @transient private lazy val sc: SparkContext = SparkContext.getOrCreate()
  @transient private lazy val targetDeltaLog: DeltaLog = gpuDeltaLog.deltaLog
  /**
   * Map to get target output attributes by name.
   * The case sensitivity of the map is set accordingly to Spark configuration.
   */
  @transient private lazy val targetOutputAttributesMap: Map[String, Attribute] = {
    val attrMap: Map[String, Attribute] = target
        .outputSet.view
        .map(attr => attr.name -> attr).toMap
    if (conf.caseSensitiveAnalysis) {
      attrMap
    } else {
      CaseInsensitiveMap(attrMap)
    }
  }

  /** Whether this merge statement has only a single insert (NOT MATCHED) clause. */
  private def isSingleInsertOnly: Boolean =
    matchedClauses.isEmpty && notMatchedBySourceClauses.isEmpty && notMatchedClauses.length == 1
  /** Whether this merge statement has no insert (NOT MATCHED) clause. */
  private def hasNoInserts: Boolean = notMatchedClauses.isEmpty

  // We over-count numTargetRowsDeleted when there are multiple matches;
  // this is the amount of the overcount, so we can subtract it to get a correct final metric.
  private var multipleMatchDeleteOnlyOvercount: Option[Long] = None

  /** See [[GpuMergeIntoCommand.effectiveMatchPredicate]]. */
  private lazy val effectiveMatchPredicate: Expression =
    GpuMergeIntoCommand.effectiveMatchPredicate(matchedClauses)

  // Set by findTouchedFiles when it built the persistent deletion vectors (see
  // joinToFindTouchedRows); writeDVs writes them and releases them.
  @transient private var discoveryDeletionVectors: Option[DiscoveryDeletionVectors] = None

  // Set by findTouchedFiles when some target rows match several source rows on the ON condition
  // of which at most one takes a WHEN MATCHED action; a copy-on-write writeAllChanges then keeps
  // one pair per row.
  private var hasNonEffectiveDuplicateMatches: Boolean = false

  /**
   * A helper column name that none of `existing` resolves to under the session's resolver.
   * `Dataset.withColumn` replaces an existing column of the same name, so a helper attached
   * under a fixed name would replace a user column that the clause expressions still reference.
   */
  private def uniqueColumnName(base: String, existing: Seq[String]): String = {
    val resolver = conf.resolver
    Iterator.from(0)
        .map(i => if (i == 0) base else s"$base$i")
        .find(candidate => !existing.exists(name => resolver(name, candidate)))
        .get
  }

  private def checkIdentityColumnHighWaterMarks(deltaTxn: OptimisticTransaction): Unit = {
    // DBR implements this in MergeIntoCommandBase, but that method is protected and the trait
    // also requires the full CPU MERGE runMerge contract. Keep this local copy aligned with the
    // DBR helper so identity-column MERGE semantics stay consistent without mixing in the trait.
    notMatchedClauses.foreach { clause =>
      val schema = deltaTxn.metadata.schema
      if (schema.length != clause.resolvedActions.length) {
        throw new IllegalStateException()
      }
      schema.zip(clause.resolvedActions.map(_.expr)).foreach {
        case (field, expr: GenerateIdentityValues) =>
          val highWaterMark = IdentityColumn.getIdentityInfo(field).highWaterMark
          if (highWaterMark != expr.generator.highWaterMarkOpt) {
            IdentityColumn.logTransactionAbort(deltaTxn.deltaLog)
            throw DeltaErrors.metadataChangedException(None)
          }
        case (field, _) =>
          if (ColumnWithDefaultExprUtils.isIdentityColumn(field) &&
              !IdentityColumn.allowExplicitInsert(field)) {
            throw new IllegalStateException()
          }
      }
    }
  }

  override lazy val metrics = Map[String, SQLMetric](
    "numSourceRows" -> createMetric(sc, "number of source rows"),
    "numSourceRowsInSecondScan" ->
        createMetric(sc, "number of source rows (during repeated scan)"),
    "numTargetRowsCopied" -> createMetric(sc, "number of target rows rewritten unmodified"),
    "numTargetRowsInserted" -> createMetric(sc, "number of inserted rows"),
    "numTargetRowsUpdated" -> createMetric(sc, "number of updated rows"),
    "numTargetRowsMatchedUpdated" ->
        createMetric(sc, "number of rows updated by a matched clause"),
    "numTargetRowsNotMatchedBySourceUpdated" ->
        createMetric(sc, "number of rows updated by a not matched by source clause"),
    "numTargetRowsDeleted" -> createMetric(sc, "number of deleted rows"),
    "numTargetRowsMatchedDeleted" ->
        createMetric(sc, "number of rows deleted by a matched clause"),
    "numTargetRowsNotMatchedBySourceDeleted" ->
        createMetric(sc, "number of rows deleted by a not matched by source clause"),
    "numTargetDeletionVectorsAdded" ->
        createMetric(sc, "number of deletion vectors added to target"),
    "numTargetDeletionVectorsRemoved" ->
        createMetric(sc, "number of deletion vectors removed from target"),
    "numTargetDeletionVectorsUpdated" ->
        createMetric(sc, "number of deletion vectors updated in target"),
    "numTargetFilesBeforeSkipping" -> createMetric(sc, "number of target files before skipping"),
    "numTargetFilesAfterSkipping" -> createMetric(sc, "number of target files after skipping"),
    "numTargetFilesRemoved" -> createMetric(sc, "number of files removed to target"),
    "numTargetFilesAdded" -> createMetric(sc, "number of files added to target"),
    "numTargetChangeFilesAdded" ->
        createMetric(sc, "number of change data capture files generated"),
    "numTargetChangeFileBytes" ->
        createMetric(sc, "total size of change data capture files generated"),
    "numTargetBytesBeforeSkipping" -> createMetric(sc, "number of target bytes before skipping"),
    "numTargetBytesAfterSkipping" -> createMetric(sc, "number of target bytes after skipping"),
    "numTargetBytesRemoved" -> createMetric(sc, "number of target bytes removed"),
    "numTargetBytesAdded" -> createMetric(sc, "number of target bytes added"),
    "numTargetPartitionsAfterSkipping" ->
        createMetric(sc, "number of target partitions after skipping"),
    "numTargetPartitionsRemovedFrom" ->
        createMetric(sc, "number of target partitions from which files were removed"),
    "numTargetPartitionsAddedTo" ->
        createMetric(sc, "number of target partitions to which files were added"),
    "executionTimeMs" ->
        createMetric(sc, "time taken to execute the entire operation"),
    "scanTimeMs" ->
        createMetric(sc, "time taken to scan the files for matches"),
    "rewriteTimeMs" ->
        createMetric(sc, "time taken to rewrite the matched files"))

  private def runMerge(spark: SparkSession): Seq[Row] = {
    recordDeltaOperation(targetDeltaLog, "delta.dml.merge") {
      val startTime = System.nanoTime()
      gpuDeltaLog.withNewTransaction(catalogTable, snapshotAtAnalysis) { deltaTxn =>
        if (hasBeenExecuted(deltaTxn, spark)) {
          val executionId = spark.sparkContext.getLocalProperty(SQLExecution.EXECUTION_ID_KEY)
          SQLMetrics.postDriverMetricUpdates(spark.sparkContext, executionId, metrics.values.toSeq)
          return Seq.empty
        }

        if (target.schema.size != deltaTxn.metadata.schema.size) {
          throw DeltaErrors.schemaChangedSinceAnalysis(
            atAnalysis = target.schema, latestSchema = deltaTxn.metadata.schema)
        }

        TypeWidening.ensureFeatureConsistentlyEnabled(
          protocol = targetFileIndex.protocol,
          metadata = targetFileIndex.metadata,
          otherProtocol = deltaTxn.protocol,
          otherMetadata = deltaTxn.metadata)

        if (canMergeSchema) {
          updateMetadata(
            spark, deltaTxn, migratedSchema.getOrElse(target.schema),
            deltaTxn.metadata.partitionColumns, deltaTxn.metadata.configuration,
            isOverwriteMode = false, rearrangeOnly = false)
        }

        checkIdentityColumnHighWaterMarks(deltaTxn)
        deltaTxn.setTrackHighWaterMarks(trackHighWaterMarks)

        prepareMergeSource(
          spark,
          source,
          condition,
          matchedClauses,
          notMatchedClauses,
          isSingleInsertOnly)

        // performedSecondSourceScan: whether writeAllChanges scanned the source a second time. The
        // insert-only write scans it once, so it has nothing to compare.
        // sourceCountedSeparately: whether findTouchedFiles counted the source rows apart from its
        // join, whose source scan counted none.
        val (deltaActions, performedSecondSourceScan, sourceCountedSeparately) = {
          if (isSingleInsertOnly && spark.conf.get(DeltaSQLConf.MERGE_INSERT_ONLY_ENABLED)) {
            (writeInsertsOnlyWhenNoMatchedClauses(spark, deltaTxn), false, false)
          } else {
            val shouldWriteDVs = shouldWritePersistentDeletionVectors(deltaTxn)
            val (filesToRewrite, countedSeparately) = findTouchedFiles(
              spark, deltaTxn, buildDeletionVectorsInDiscovery(shouldWriteDVs))
            // Without touched files or inserts no row changes, so skip the write, which would
            // scan the source only to join it with no target rows.
            val needsWrite = filesToRewrite.nonEmpty || notMatchedClauses.nonEmpty
            val newWrittenFiles = if (needsWrite) {
              withStatusCode("DELTA", "Writing merged data") {
                writeAllChanges(
                  spark, deltaTxn, filesToRewrite, writeUnmodifiedRows = !shouldWriteDVs)
              }
            } else {
              Nil
            }
            val actions = if (shouldWriteDVs) {
              newWrittenFiles ++ writeDVs(spark, deltaTxn, filesToRewrite)
            } else {
              filesToRewrite.map(_.remove) ++ newWrittenFiles
            }
            (actions, needsWrite, countedSeparately)
          }
        }

        // Metrics should be recorded before commit (where they are written to delta logs).
        metrics("executionTimeMs").set((System.nanoTime() - startTime) / 1000 / 1000)
        deltaTxn.registerSQLMetrics(spark, metrics)

        // This is a best-effort sanity check. Where the optimizer removed the source scan of the
        // join in findTouchedFiles (see there), findTouchedFiles counted the source rows
        // separately. Without insert clauses, the write's join usually keeps no source row that
        // has no match (a right outer or inner join), so the optimizer can remove its source scan
        // on the same condition too, and the write then counts 0 source rows. That count is not
        // compared. With insert clauses the write keeps every source row, so its scan cannot be
        // removed.
        val secondScanMayBeRemoved = sourceCountedSeparately && notMatchedClauses.isEmpty &&
          metrics("numSourceRowsInSecondScan").value == 0
        if (performedSecondSourceScan && !secondScanMayBeRemoved &&
            metrics("numSourceRowsInSecondScan").value >= 0 &&
            metrics("numSourceRows").value != metrics("numSourceRowsInSecondScan").value) {
          log.warn(s"Merge source has ${metrics("numSourceRows").value} rows in initial scan but " +
              s"${metrics("numSourceRowsInSecondScan").value} rows in second scan")
          if (conf.getConf(DeltaSQLConf.MERGE_FAIL_IF_SOURCE_CHANGED)) {
            throw DeltaErrors.sourceNotDeterministicInMergeException(spark)
          }
        }

        val finalActions = createSetTransaction(spark, targetDeltaLog).toSeq ++ deltaActions
        deltaTxn.commitIfNeeded(
          finalActions,
          DeltaOperations.Merge(
            Option(condition),
            matchedClauses.map(DeltaOperations.MergePredicate(_)),
            notMatchedClauses.map(DeltaOperations.MergePredicate(_)),
            notMatchedBySourcePredicates =
              notMatchedBySourceClauses.map(DeltaOperations.MergePredicate(_))
          ),
          RowTracking.addPreservedRowTrackingTagIfNotSet(deltaTxn.snapshot))

        // Record metrics
        val stats = GpuMergeStats.fromMergeSQLMetrics(
          metrics, condition, matchedClauses, notMatchedClauses, notMatchedBySourceClauses,
          deltaTxn.metadata.partitionColumns.nonEmpty,
          performedSecondSourceScan && !secondScanMayBeRemoved)
        recordDeltaEvent(targetDeltaLog, "delta.dml.merge.stats", data = stats)

      }
      spark.sharedState.cacheManager.recacheByPlan(spark, target)
    }
    // This is needed to make the SQL metrics visible in the Spark UI. Also this needs
    // to be outside the recordMergeOperation because this method will update some metric.
    val executionId = spark.sparkContext.getLocalProperty(SQLExecution.EXECUTION_ID_KEY)
    SQLMetrics.postDriverMetricUpdates(spark.sparkContext, executionId, metrics.values.toSeq)
    Seq(Row(metrics("numTargetRowsUpdated").value + metrics("numTargetRowsDeleted").value +
            metrics("numTargetRowsInserted").value, metrics("numTargetRowsUpdated").value,
            metrics("numTargetRowsDeleted").value, metrics("numTargetRowsInserted").value))
  }

  override def run(spark: SparkSession): Seq[Row] = {
    val (materializeSource, _) = shouldMaterializeSource(spark, source, isSingleInsertOnly)
    try {
      if (materializeSource) {
        runWithMaterializedSourceLostRetries(spark, targetDeltaLog, metrics, mergeOnce)
      } else {
        mergeOnce(spark)
      }
    } finally {
      releaseDiscoveryDeletionVectors()
    }
  }

  /** One attempt of the merge; a retry must not use the deletion vectors of an earlier one. */
  private def mergeOnce(spark: SparkSession): Seq[Row] = {
    releaseDiscoveryDeletionVectors()
    runMerge(spark)
  }

  /**
   * Finds the target files that `writeAllChanges` has to read, by joining the source with the
   * target on the merge condition (see `discoveryJoin`): an inner join or, with NOT MATCHED BY
   * SOURCE clauses, a right outer join that also keeps the target rows without a source match that
   * take such an action. The files are those with a row that a clause changes and, with insert
   * clauses, also those with a matched row, so that its source row is not inserted (see
   * `joinToFindTouchedFiles` and `joinToFindTouchedRows`). With `buildDeletionVectors`, the join
   * also builds the deletion vectors of the target rows that a WHEN MATCHED or WHEN NOT MATCHED BY
   * SOURCE clause modifies, for `writeDVs` to persist.
   *
   * @return the touched files, and whether the source rows were counted apart from the join
   *         because its source scan counted none
   */
  private def findTouchedFiles(
      spark: SparkSession,
      deltaTxn: OptimisticTransaction,
      buildDeletionVectors: Boolean
  ): (Seq[AddFile], Boolean) = recordMergeOperation(sqlMetricName = "scanTimeMs") {

    // Prune the files whose rows can neither match a source row nor take a NOT MATCHED BY SOURCE
    // action.
    val targetOnlyPredicates =
      splitConjunctivePredicates(condition).filter(_.references.subsetOf(target.outputSet))
    val dataSkippedFiles = deltaTxn.filterFiles(
      dataSkippingFilters(
        targetOnlyPredicates, matchedClauses, notMatchedClauses, notMatchedBySourceClauses),
      keepNumRecords = true)

    // UDF to increment metrics
    val incrSourceRowCountCol = makeMetricUpdateUDF("numSourceRows")
    val sourceDF = getMergeSource.df
        .filter(incrSourceRowCountCol)

    val touchedAddFiles = if (buildDeletionVectors) {
      joinToFindTouchedRows(spark, deltaTxn, sourceDF, dataSkippedFiles)
    } else {
      joinToFindTouchedFiles(spark, deltaTxn, sourceDF, dataSkippedFiles)
    }

    // The join counts the source rows in its source scan, which the optimizer removes where it
    // proves that no source row can join: when the target is empty, with an ON condition of
    // false, or when it knows the source to be empty. numSourceRows would then be 0, so count the
    // source once more whenever the scan counted no row. That also counts a source without rows
    // a second time, and with a source that is not materialized, rows added between the scan and
    // the count go to numSourceRows, which the write's scan is then compared with, so
    // failIfSourceChanged does not detect that change.
    val countedSeparately = metrics("numSourceRows").value == 0
    if (countedSeparately) {
      // Without the counting filter, so that no task of this count adds to the metric.
      metrics("numSourceRows").set(getMergeSource.df.count())
    }

    // Update metrics
    metrics("numTargetFilesBeforeSkipping") += deltaTxn.snapshot.numOfFiles
    metrics("numTargetBytesBeforeSkipping") += deltaTxn.snapshot.sizeInBytes
    val (afterSkippingBytes, afterSkippingPartitions) =
      totalBytesAndDistinctPartitionValues(dataSkippedFiles)
    metrics("numTargetFilesAfterSkipping") += dataSkippedFiles.size
    metrics("numTargetBytesAfterSkipping") += afterSkippingBytes
    metrics("numTargetPartitionsAfterSkipping") += afterSkippingPartitions
    val (removedBytes, removedPartitions) = totalBytesAndDistinctPartitionValues(touchedAddFiles)
    metrics("numTargetFilesRemoved") += touchedAddFiles.size
    metrics("numTargetBytesRemoved") += removedBytes
    metrics("numTargetPartitionsRemovedFrom") += removedPartitions
    (touchedAddFiles, countedSeparately)
  }

  /**
   * The join of `findTouchedFiles` without deletion vectors: returns the touched files.
   *
   * A file is touched when one of its rows takes a WHEN MATCHED or WHEN NOT MATCHED BY SOURCE
   * action. With WHEN NOT MATCHED clauses, the file of every matched pair is touched as well: the
   * write joins the source with the touched files only, so a source row whose matches all lie in
   * untouched files would be inserted. The rows of the other files are unchanged and stay where
   * they are.
   */
  private def joinToFindTouchedFiles(
      spark: SparkSession,
      deltaTxn: OptimisticTransaction,
      sourceDF: DataFrame,
      dataSkippedFiles: Seq[AddFile]): Seq[AddFile] = {

    // Accumulator to collect all the distinct touched files
    val touchedFilesAccum = new SetAccumulator[String]()
    spark.sparkContext.register(touchedFilesAccum, TOUCHED_FILES_ACCUM_NAME)

    // Join the source and target table using the merge condition to find touched files (see
    // discoveryJoin). The join adds three columns:
    // - on the target, a monotonically increasing row id, to identify the target rows that
    //     several source rows match;
    // - on the target, the name of the file the row is from, to record the files of the rows that
    //     take an action;
    // - with NOT MATCHED BY SOURCE clauses, on the source, a marker that tells the matched pairs
    //     from the target-only rows.
    val targetPlanDF = Dataset.ofRows(spark, buildTargetPlanWithFiles(deltaTxn, dataSkippedFiles))
    // The helper names are chosen to be absent from both sides (see uniqueColumnName), so
    // attaching them cannot replace a user column and they resolve unambiguously after the join.
    val userColumns = sourceDF.columns.toSeq ++ targetPlanDF.columns.toSeq
    val rowIdCol = uniqueColumnName(ROW_ID_COL, userColumns)
    val fileNameCol = uniqueColumnName(FILE_NAME_COL, userColumns :+ rowIdCol)
    val targetDF = targetPlanDF
        .withColumn(rowIdCol, monotonically_increasing_id())
        .withColumn(fileNameCol, input_file_name())
    val (joinedDF, isMatchedPair) = discoveryJoin(sourceDF, targetDF, condition,
      notMatchedBySourceClauses,
      uniqueColumnName(SOURCE_ROW_PRESENT_COL, userColumns ++ Seq(rowIdCol, fileNameCol)))

    // A pair is an effective match when it takes a WHEN MATCHED action; only effective matches can
    // make a target row ambiguous (Databricks Runtime 16.0+ semantics, see
    // effectiveMatchPredicate). The WHEN MATCHED conditions are evaluated only for the pairs.
    val isEffectiveMatch = onlyWhere(isMatchedPair,
      DFUDFShims.exprToColumn(EqualNullSafe(effectiveMatchPredicate, Literal.TrueLiteral)))
    // Records the touched file names in the accumulator. Its UDF returns 1 for every row, recorded
    // or not, so the multiple-match checks below count every joined pair. Without WHEN NOT MATCHED
    // clauses only the rows that take an action are recorded: the effective matches and the
    // target-only rows that remain. Otherwise, or when every matched pair takes an action, all are.
    val recordTouchedFile =
      if (notMatchedClauses.nonEmpty || matchedClauses.exists(_.condition.isEmpty)) {
        udf(new GpuDeltaRecordTouchedFileNameUDF(touchedFilesAccum)).asNondeterministic()(
          col(fileNameCol))
      } else {
        // The argument is never NULL: the UDF returns NULL rather than 1 for it, and the sums
        // below would miss the row.
        udf(new GpuDeltaRecordTouchedFilesStringBoolUDF(touchedFilesAccum)).asNondeterministic()(
          col(fileNameCol), !isMatchedPair || isEffectiveMatch)
      }

    // Process the matches from the join to record touched files and find multiple matches.
    val collectTouchedFiles = joinedDF
        .select(col(rowIdCol), recordTouchedFile.as("one"),
          when(isEffectiveMatch, lit(1)).otherwise(lit(0)).as("effective"),
          isMatchedPair.as("pair"))

    // Calculate frequency of matches per target row: all joined pairs and effective pairs. A
    // target-only row is its target row's only joined row and cannot be a multiple match, so it
    // stays out of the shuffle. The filter must keep the projection with the nondeterministic UDF
    // below it, which records every row's file:
    //  - Spark does not push the filter below that projection (PushPredicateThroughNonJoin
    //    requires deterministic fields).
    //  - Where the optimizer proves that no row is a pair, `pair` folds to false. With a source
    //    it knows to be empty, or an ON condition with a false conjunct (which
    //    PushPredicateThroughJoin and PruneFilters turn into an empty source side), and, in Spark
    //    versions where it checks the join condition itself, for an ON condition of false,
    //    PropagateEmptyRelation turns the outer join into the target with NULL source columns.
    //    FoldablePropagation and constant folding then make `pair` false. A filter on `pair`
    //    alone would then fold to false, and PruneFilters would replace it, and the projection,
    //    with an empty relation. The UDF returns 1 for every row, so `one != 1` keeps no row, but
    //    the optimizer cannot evaluate it.
    val matchedRowCounts = collectTouchedFiles.filter(col("pair") || col("one") =!= lit(1))
        .groupBy(rowIdCol)
        .agg(sum("one").as("count"), sum("effective").as("effectiveCount"))

    // Get multiple matches and simultaneously collect (using touchedFilesAccum) the file names
    // multipleMatchCount = # of target rows with more than 1 effective matching source row
    // multipleMatchSum = total # of effective matched rows of those target rows
    // nonEffectiveDuplicates = # of target rows matched by several source rows of which at most
    //   one takes a WHEN MATCHED action; a copy-on-write writeAllChanges keeps one pair for each
    val multipleMatchRow = matchedRowCounts
        .select(
          coalesce(sum(when(col("effectiveCount") > 1, lit(1L))), lit(0L)),
          coalesce(sum(when(col("effectiveCount") > 1, col("effectiveCount"))), lit(0L)),
          coalesce(sum(when(col("count") > 1 && col("effectiveCount") <= 1, lit(1L))), lit(0L)))
        .collect()
        .head
    val multipleMatchCount = multipleMatchRow.getLong(0)
    val multipleMatchSum = multipleMatchRow.getLong(1)
    hasNonEffectiveDuplicateMatches = multipleMatchRow.getLong(2) > 0
    checkMultipleMatches(spark, duplicateCount = multipleMatchSum - multipleMatchCount)

    // Get the AddFiles using the touched file names.
    val touchedFileNames = touchedFilesAccum.value.iterator().asScala.toSeq
    logTrace(s"findTouchedFiles: files to read:\n\t${touchedFileNames.mkString("\n\t")}")

    val nameToAddFileMap = generateCandidateFileMap(targetDeltaLog.dataPath, dataSkippedFiles)
    touchedFileNames.map(f => getTouchedFile(targetDeltaLog.dataPath, f, nameToAddFileMap))
  }

  /**
   * Fails the MERGE when a target row matches several source rows that take a WHEN MATCHED action,
   * unless the only clause is an unconditional delete. `duplicateCount` is, over the target rows
   * with effective matches, the number of effective matches minus one, summed.
   */
  private def checkMultipleMatches(spark: SparkSession, duplicateCount: Long): Unit = {
    val hasMultipleMatches = duplicateCount > 0

    // Throw error if multiple matches are ambiguous or cannot be computed correctly.
    val canBeComputedUnambiguously = {
      // Multiple matches are not ambiguous when there is only one unconditional delete as
      // all the matched row pairs in the 2nd join in `writeAllChanges` will get deleted.
      val isUnconditionalDelete = matchedClauses.headOption match {
        case Some(DeltaMergeIntoMatchedDeleteClause(None)) => true
        case _ => false
      }
      matchedClauses.size == 1 && isUnconditionalDelete
    }

    if (hasMultipleMatches && !canBeComputedUnambiguously) {
      throw DeltaErrors.multipleSourceRowMatchingTargetRowInMergeException(spark)
    }

    if (hasMultipleMatches) {
      // This is only allowed for delete-only queries.
      // This query will count the duplicates for numTargetRowsDeleted in Job 2,
      // because we count matches after the join and not just the target rows.
      // We have to compensate for this by subtracting the duplicates later,
      // so we need to record them here.
      multipleMatchDeleteOnlyOvercount = Some(duplicateCount)
    }
  }

  /**
   * Whether `findTouchedFiles` builds the persistent deletion vectors. Its join pairs every target
   * row that a WHEN MATCHED clause updates or deletes with its source rows, and with NOT MATCHED BY
   * SOURCE clauses it also keeps every target row without a source match that one of them updates
   * or deletes: exactly the rows `writeDVs` marks. Building the DVs there saves joining the source
   * with every row of the touched files a second time.
   */
  private def buildDeletionVectorsInDiscovery(shouldWriteDVs: Boolean): Boolean =
    shouldWriteDVs && (matchedClauses.nonEmpty || notMatchedBySourceClauses.nonEmpty) &&
      rapidsConf.isDeltaMergeDiscoveryDeletionVectorsEnabled

  /**
   * The join of `findTouchedFiles` that also builds the deletion vectors. Instead of a row ID and
   * the file path, each target row carries its file's ID and its physical row index, which identify
   * the row as uniquely; the file path is replaced by its ID before the join's shuffle.
   *
   * Without NOT MATCHED BY SOURCE clauses the join is an inner join. With them it is a right outer
   * join that keeps the joined pairs and, of the target rows without a source match, only those
   * that a WHEN NOT MATCHED BY SOURCE clause modifies, as the low shuffle merge's discovery does. A
   * marker column on the source tells the two kinds of rows apart, because source columns can be
   * null themselves (see `discoveryJoin`). When WHEN NOT MATCHED BY SOURCE clauses are the only
   * clauses, a pair changes no row, cannot make its target row ambiguous and does not make the
   * write read its file, so the join keeps only the target rows without a match.
   *
   * Each kept row yields (file ID, row index, kind), the kind being one of `MergeRowKind`: a pair
   * that takes a WHEN MATCHED action (`PairWithAction`), a pair that takes none
   * (`PairWithoutAction`), or a target row without a source match that a WHEN NOT MATCHED BY
   * SOURCE clause modifies (`TargetOnlyWithAction`). Per file, the count of effective pairs and
   * the bitmap of the effectively matched rows give the multiple-match check (duplicates are
   * effective pairs minus distinct effectively matched rows, as in the low shuffle merge); the
   * target rows without a match are not pairs and stay out of it. A pair without an action only
   * puts its file in the result.
   * The file's new deletion vector marks the effectively matched rows and the kept target rows
   * without a match. A pair satisfies the merge condition, so these are exactly the rows `writeDVs`
   * would mark. The bitmaps stay on the executors until `writeDVs` persists them.
   *
   * The touched files are the files `writeAllChanges` has to read. With insert clauses that is
   * every file with a pair or a modified row: a source row whose matches all lie in files the write
   * does not read would look unmatched there and be inserted. Without insert clauses the write
   * emits only the rows that the deletion vectors mark, so it reads only the files that get one.
   */
  private def joinToFindTouchedRows(
      spark: SparkSession,
      deltaTxn: OptimisticTransaction,
      sourceDF: DataFrame,
      dataSkippedFiles: Seq[AddFile]): Seq[AddFile] = {
    import GpuDeletionVectorBitmapGenerator.MergeRowKind
    val nameToAddFileMap = generateCandidateFileMap(targetDeltaLog.dataPath, dataSkippedFiles)
    val files = GpuDeletionVectorBitmapGenerator.candidateFiles(
      nameToAddFileMap, DeletionVectorUtils.deletionVectorsReadable(deltaTxn.snapshot))
    val fileIndex = new TahoeBatchFileIndex(
      spark, "merge", dataSkippedFiles, deltaTxn.deltaLog, deltaTxn.deltaLog.dataPath,
      deltaTxn.snapshot)
    val sourceNames = sourceDF.queryExecution.analyzed.output.map(_.name)
    val targetScan = DMLWithDeletionVectorsHelperShims.createTargetDfForGpuScanningForMatches(
      spark, target, fileIndex, sourceNames)
    val takenNames = sourceNames ++ targetScan.dataFrame.columns.toSeq
    val lookupPathCol = uniqueColumnName(FILE_NAME_COL, takenNames)
    val fileIdCol = uniqueColumnName(FILE_ID_COL, takenNames :+ lookupPathCol)
    val fileIds = GpuDeletionVectorBitmapGenerator.fileIdLookup(
      spark, files, lookupPathCol, fileIdCol)
    // Look the file ID up next to the scan, so the path does not reach the join's shuffle.
    val targetColumns = targetScan.dataFrameWithoutFilePath.queryExecution.analyzed.output
        .map(DFUDFShims.exprToColumn(_)) :+ col(fileIdCol)
    val targetDF = targetScan.dataFrame
        .join(broadcast(fileIds), targetScan.filePathColumn === col(lookupPathCol), "left_outer")
        .select(targetColumns: _*)
    // With only WHEN NOT MATCHED BY SOURCE clauses a pair changes no row and cannot make its target
    // row ambiguous, and the write reads only the files with a modified row, so discovery needs
    // only the target-only rows.
    val (joinedDF, isMatchedPair) = discoveryJoin(sourceDF, targetDF, condition,
      notMatchedBySourceClauses,
      uniqueColumnName(SOURCE_ROW_PRESENT_COL, takenNames ++ Seq(lookupPathCol, fileIdCol)),
      keepPairs = matchedClauses.nonEmpty || notMatchedClauses.nonEmpty)
    val rowKind = when(isMatchedPair,
      when(DFUDFShims.exprToColumn(effectiveMatchPredicate), lit(MergeRowKind.PairWithAction))
          .otherwise(lit(MergeRowKind.PairWithoutAction)))
        .otherwise(lit(MergeRowKind.TargetOnlyWithAction))
    // buildMergeFileMatches reads the columns by position: file ID, row index, row kind.
    val joinedRows = joinedDF.select(col(fileIdCol), targetScan.rowIndexColumn, rowKind)

    val queryExecution = joinedRows.queryExecution
    val (fileMatches, modifiedFiles) = SQLExecution.withNewExecutionId(
      queryExecution, Some("MERGE touched files and deletion vectors")) {
      val matches = GpuDeletionVectorBitmapGenerator.buildMergeFileMatches(
        spark, queryExecution.toRdd, files)
      // The bitmaps wait on the executors until the changed rows are written. Blocks lost by then
      // are recomputed from the discovery join, as for any persisted RDD (writeDVs keeps the
      // recomputation from counting the source rows again).
      matches.setName(DISCOVERY_DELETION_VECTORS_RDD_NAME).persist(StorageLevel.MEMORY_AND_DISK)
      // Until discoveryDeletionVectors holds the RDD, for run to release, a failure releases it.
      try {
        val fileMatches = matches.map(_.copy(modifiedRowsBitmap = null)).collect()
        val modifiedFiles = fileMatches.filter(_.modifiedRows > 0)
        discoveryDeletionVectors = Some(DiscoveryDeletionVectors(matches, files,
          modifiedFiles.map(_.fileId).toSeq, nameToAddFileMap))
        (fileMatches, modifiedFiles)
      } catch {
        case t: Throwable =>
          try {
            matches.unpersist(blocking = false)
          } catch {
            case NonFatal(e) => t.addSuppressed(e)
          }
          throw t
      }
    }

    // The write of DVs keeps every pair (the merge processor drops those without an action), so
    // unlike joinToFindTouchedFiles this needs no count of the pairs that take no action.
    val effectivePairs = fileMatches.map(_.effectivePairs).sum
    val effectiveRows = fileMatches.map(_.effectiveRows).sum
    val effectiveDuplicates = effectivePairs - effectiveRows
    checkMultipleMatches(spark, effectiveDuplicates)

    // Every file in fileMatches has a pair or a modified row (see the scaladoc for why those are
    // the files to read with insert clauses, and the files with modified rows without them).
    val touchedMatches = if (hasNoInserts) modifiedFiles else fileMatches
    val touchedAddFiles = touchedMatches.map(m => nameToAddFileMap(files.paths(m.fileId))).toSeq
    logTrace("findTouchedFiles: files to read:\n\t" + touchedAddFiles.map(_.path).mkString("\n\t"))
    touchedAddFiles
  }

  /**
   * Unpersists the deletion vectors that discovery built, if any. It only logs a non-fatal failure,
   * so that it cannot replace an error that its caller is propagating; Spark's ContextCleaner
   * removes the blocks of an RDD that is not unpersisted once the RDD is garbage collected.
   */
  private def releaseDiscoveryDeletionVectors(): Unit = {
    discoveryDeletionVectors.foreach { dvs =>
      try {
        dvs.matches.unpersist(blocking = false)
      } catch {
        case NonFatal(e) =>
          logWarning("Could not unpersist the MERGE discovery deletion vectors", e)
      }
    }
    discoveryDeletionVectors = None
  }

  /**
   * This is an optimization of the case when there is no update clause for the merge.
   * We perform an left anti join on the source data to find the rows to be inserted.
   *
   * This will currently only optimize for the case when there is a _single_ notMatchedClause.
   */
  private def writeInsertsOnlyWhenNoMatchedClauses(
      spark: SparkSession,
      deltaTxn: OptimisticTransaction
  ): Seq[FileAction] = recordMergeOperation(sqlMetricName = "rewriteTimeMs") {

    // UDFs to update metrics
    val incrSourceRowCountCol = makeMetricUpdateUDF("numSourceRows")
    val incrInsertedCountCol = makeMetricUpdateUDF("numTargetRowsInserted")

    val outputColNames = getTargetOutputCols(deltaTxn).map(_.name)
    // we use head here since we know there is only a single notMatchedClause
    val outputExprs = notMatchedClauses.head.resolvedActions.map(_.expr)
    val outputCols = outputExprs.zip(outputColNames).map { case (expr, name) =>
      DFUDFShims.exprToColumn(Alias(expr, name)())
    }

    // source DataFrame
    val sourceDF = getMergeSource.df
        .filter(incrSourceRowCountCol)
        .filter(DFUDFShims.exprToColumn(
          notMatchedClauses.head.condition.getOrElse(Literal.TrueLiteral)))

    // Skip data based on the merge condition
    val conjunctivePredicates = splitConjunctivePredicates(condition)
    val targetOnlyPredicates =
      conjunctivePredicates.filter(_.references.subsetOf(target.outputSet))
    val dataSkippedFiles = deltaTxn.filterFiles(targetOnlyPredicates)

    // target DataFrame
    val targetDF = Dataset.ofRows(
      spark, buildTargetPlanWithFiles(deltaTxn, dataSkippedFiles))

    val insertDf = sourceDF.join(targetDF, DFUDFShims.exprToColumn(condition), "leftanti")
        .select(outputCols: _*)
        .filter(incrInsertedCountCol)

    val newFiles = deltaTxn
        .writeFiles(repartitionIfNeeded(spark, insertDf, deltaTxn.metadata.partitionColumns))

    // Update metrics
    metrics("numTargetFilesBeforeSkipping") += deltaTxn.snapshot.numOfFiles
    metrics("numTargetBytesBeforeSkipping") += deltaTxn.snapshot.sizeInBytes
    val (afterSkippingBytes, afterSkippingPartitions) =
      totalBytesAndDistinctPartitionValues(dataSkippedFiles)
    metrics("numTargetFilesAfterSkipping") += dataSkippedFiles.size
    metrics("numTargetBytesAfterSkipping") += afterSkippingBytes
    metrics("numTargetPartitionsAfterSkipping") += afterSkippingPartitions
    metrics("numTargetFilesRemoved") += 0
    metrics("numTargetBytesRemoved") += 0
    metrics("numTargetPartitionsRemovedFrom") += 0
    val (addedBytes, addedPartitions) = totalBytesAndDistinctPartitionValues(newFiles)
    metrics("numTargetFilesAdded") += newFiles.count(_.isInstanceOf[AddFile])
    metrics("numTargetBytesAdded") += addedBytes
    metrics("numTargetPartitionsAddedTo") += addedPartitions
    newFiles
  }

  /**
   * Writes deletion vectors for the target rows that the merge updated or deleted and returns the
   * file actions that attach them. The DVs come from the bitmaps that discovery built, or else
   * from joining the source with the touched files again.
   */
  private def writeDVs(
      spark: SparkSession,
      deltaTxn: OptimisticTransaction,
      filesToRewrite: Seq[AddFile]): Seq[FileAction] = {
    if (filesToRewrite.isEmpty) {
      releaseDiscoveryDeletionVectors()
      Nil
    } else {
      val touchedFiles = discoveryDeletionVectors match {
        case Some(dvs) if dvs.dvFileIds.isEmpty =>
          // The files are read only for the source rows to insert; no row gets a DV.
          releaseDiscoveryDeletionVectors()
          Nil
        case Some(dvs) =>
          // Blocks of the bitmaps lost since discovery are recomputed from the discovery join.
          // If Spark must rerun the join's source scan for that, the scan counts its rows into
          // numSourceRows again, so keep the count that discovery made.
          val discoveredSourceRows = metrics("numSourceRows").value
          try {
            GpuDeletionVectorBitmapGenerator.writeMergeDeletionVectors(
              spark, deltaTxn, dvs.matches, dvs.files, dvs.dvFileIds, dvs.nameToAddFileMap)
          } finally {
            metrics("numSourceRows").set(discoveredSourceRows)
            releaseDiscoveryDeletionVectors()
          }
        case None if matchedClauses.isEmpty && notMatchedBySourceClauses.isEmpty =>
          // Only insert clauses (several, or the insert-only write disabled): the files are read
          // only for the source rows to insert, and no row gets a DV, so joining again would only
          // scan the source a third time.
          Nil
        case None =>
          findTouchedFilesByJoiningAgain(spark, deltaTxn, filesToRewrite)
      }

      if (touchedFiles.isEmpty) {
        metrics("numTargetFilesRemoved").set(0L)
        metrics("numTargetBytesRemoved").set(0L)
        metrics("numTargetPartitionsRemovedFrom").set(0L)
        Nil
      } else {
        val (dvActions, metricMap) =
          GpuDeletionVectorBitmapGenerator.processUnmodifiedData(spark, touchedFiles, deltaTxn)
        metrics("numTargetDeletionVectorsAdded")
          .set(metricMap.getOrElse("numDeletionVectorsAdded", 0L))
        metrics("numTargetDeletionVectorsRemoved")
          .set(metricMap.getOrElse("numDeletionVectorsRemoved", 0L))
        metrics("numTargetDeletionVectorsUpdated")
          .set(metricMap.getOrElse("numDeletionVectorsUpdated", 0L))
        metrics("numTargetFilesRemoved").set(metricMap.getOrElse("numRemovedFiles", 0L))

        val fullyRemovedFiles = touchedFiles.filter(_.isFullyReplaced()).map(_.fileLogEntry)
        val (removedBytes, removedPartitions) =
          totalBytesAndDistinctPartitionValues(fullyRemovedFiles)
        metrics("numTargetBytesRemoved").set(removedBytes)
        metrics("numTargetPartitionsRemovedFrom").set(removedPartitions)
        dvActions
      }
    }
  }

  /**
   * Joins the source with the touched files again to find the rows that a WHEN MATCHED or
   * WHEN NOT MATCHED BY SOURCE clause modifies, when discovery did not build them.
   */
  private def findTouchedFilesByJoiningAgain(
      spark: SparkSession,
      deltaTxn: OptimisticTransaction,
      filesToRewrite: Seq[AddFile]): Seq[TouchedFileWithDV] = {
    val fileIndex = new TahoeBatchFileIndex(
      spark, "merge", filesToRewrite, deltaTxn.deltaLog,
      deltaTxn.deltaLog.dataPath, deltaTxn.snapshot)
    val sourceDf = getMergeSource.df
    val targetNames = target.output.map(_.name)
    val sourceRowPresentCol = uniqueColumnName(
      SOURCE_ROW_PRESENT_COL, sourceDf.queryExecution.analyzed.output.map(_.name) ++ targetNames)
    val sourceWithMarker = sourceDf.withColumn(sourceRowPresentCol, lit(true))
    val targetScan = DMLWithDeletionVectorsHelperShims.createTargetDfForGpuScanningForMatches(
      spark,
      target,
      fileIndex,
      sourceWithMarker.queryExecution.analyzed.output.map(_.name))
    val joinType = if (notMatchedBySourceClauses.isEmpty) "inner" else "rightOuter"
    val joinedDf = sourceWithMarker.join(
      targetScan.dataFrame, DFUDFShims.exprToColumn(condition), joinType)
    val nameToAddFileMap = generateCandidateFileMap(targetDeltaLog.dataPath, filesToRewrite)
    GpuDeletionVectorBitmapGenerator.findTouchedFiles(
      spark,
      deltaTxn,
      hasReadableDVs = DeletionVectorUtils.deletionVectorsReadable(deltaTxn.snapshot),
      targetScan.copy(dataFrame = joinedDf),
      filesToRewrite,
      DFUDFShims.exprToColumn(generateFilterForModifiedRows(sourceRowPresentCol, None,
        innerJoin = joinType == "inner")),
      nameToAddFileMap)
  }

  /**
   * The rows of the join of the source with the target that a WHEN MATCHED or a WHEN NOT MATCHED
   * BY SOURCE clause modifies.
   *
   * A NOT MATCHED BY SOURCE condition references only the target, and a WHEN MATCHED condition
   * may too. Neither must be evaluated for the rows of the other kind, where it can fail (an
   * invalid cast under ANSI, say): a WHEN MATCHED condition for a target row without a match, a
   * NOT MATCHED BY SOURCE condition for a matched row. Each kind's conditions are therefore
   * evaluated only where its row check holds (see `onlyWhere`), which also keeps them above the
   * join: the check references the source, so Spark cannot push the conditions into the target
   * scan. For an inner join, see `innerJoin`.
   *
   * @param sourceRowPresentCol a column of the source that is true for every source row
   * @param targetRowPresentCol a column of the target that is true for every target row, when
   *                            the join can leave the target side null
   * @param innerJoin whether the join is an inner join, which Spark merges a deterministic filter
   *                  into: the WHEN MATCHED conditions are then guarded by an `opaquePredicate`,
   *                  which keeps them out of the join's condition
   */
  private def generateFilterForModifiedRows(
      sourceRowPresentCol: String,
      targetRowPresentCol: Option[String],
      innerJoin: Boolean): Expression = {
    val sourceRowPresent = col(sourceRowPresentCol)
    val matchedExpression = if (matchedClauses.nonEmpty) {
      // An outer join can leave either side null. A null-safe ON condition can then match the
      // null-filled side when re-evaluated here, so check row presence before clause conditions.
      val isPair = targetRowPresentCol.map(col(_).isNotNull).getOrElse(lit(true)) &&
          sourceRowPresent.isNotNull
      val conditions = DFUDFShims.exprToColumn(And(condition, clauseDisjunction(matchedClauses)))
      DFUDFShims.columnToExpr(
        onlyWhere(if (innerJoin) opaquePredicate(isPair) else isPair, conditions))
    } else {
      Literal.FalseLiteral
    }
    val notMatchedBySourceExpression = if (notMatchedBySourceClauses.nonEmpty) {
      DFUDFShims.columnToExpr(onlyWhere(sourceRowPresent.isNull,
        DFUDFShims.exprToColumn(clauseDisjunction(notMatchedBySourceClauses))))
    } else {
      Literal.FalseLiteral
    }
    Or(matchedExpression, notMatchedBySourceExpression)
  }

  /**
   * The source rows without a match that a WHEN NOT MATCHED clause inserts. The WHEN NOT MATCHED
   * conditions are evaluated only for those rows (see `onlyWhere`), as they can fail for the
   * matched rows; as part of an AND, Spark could push them below the join into the source scan.
   */
  private def generateFilterForNewRows(targetRowPresentCol: String): Expression = {
    if (notMatchedClauses.nonEmpty) {
      DFUDFShims.columnToExpr(onlyWhere(col(targetRowPresentCol).isNull,
        DFUDFShims.exprToColumn(clauseDisjunction(notMatchedClauses))))
    } else {
      Literal.FalseLiteral
    }
  }

  private def shouldWritePersistentDeletionVectors(
      deltaTxn: OptimisticTransaction): Boolean = {
    conf.getConf(DeltaSQLConf.MERGE_USE_PERSISTENT_DELETION_VECTORS) &&
      DeletionVectorUtils.deletionVectorsWritable(deltaTxn.snapshot)
  }

  private def writeAllChanges(
      spark: SparkSession,
      deltaTxn: OptimisticTransaction,
      filesToRewrite: Seq[AddFile],
      writeUnmodifiedRows: Boolean
  ): Seq[FileAction] = recordMergeOperation(sqlMetricName = "rewriteTimeMs") {
    import org.apache.spark.sql.catalyst.expressions.Literal.{FalseLiteral, TrueLiteral}

    val cdcEnabled = DeltaConfigs.CHANGE_DATA_FEED.fromMetaData(deltaTxn.metadata)

    var targetOutputCols = getTargetOutputCols(deltaTxn)
    var outputRowSchema = deltaTxn.metadata.schema

    // When we have duplicate matches (only allowed when the whenMatchedCondition is a delete with
    // no match condition) we will incorrectly generate duplicate CDC rows.
    // Duplicate matches can be due to:
    // - Duplicate rows in the source w.r.t. the merge condition
    // - A target-only or source-only merge condition, which essentially turns our join into a cross
    //   join with the target/source satisfiying the merge condition.
    // These duplicate matches are dropped from the main data output since this is a delete
    // operation, but the duplicate CDC rows are not removed by default.
    // See https://github.com/delta-io/delta/issues/1274

    // We address this specific scenario by adding row ids to the target before performing our join.
    // There should only be one CDC delete row per target row so we can use these row ids to dedupe
    // the duplicate CDC delete rows.

    // We also need to address the scenario when there are duplicate matches with delete and we
    // insert duplicate rows. Here we need to additionally add row ids to the source before the
    // join to avoid dropping these valid duplicate inserted rows and their corresponding cdc rows.

    // When there is an insert clause, we set SOURCE_ROW_ID_COL=null for all delete rows because we
    // need to drop the duplicate matches.
    val isDeleteWithDuplicateMatchesAndCdc = multipleMatchDeleteOnlyOvercount.nonEmpty && cdcEnabled

    // Generate a new logical plan that has same output attributes exprIds as the target plan.
    // This allows us to apply the existing resolved update/insert expressions.
    val newTarget = buildTargetPlanWithFiles(deltaTxn, filesToRewrite)
    val joinType = if (writeUnmodifiedRows) {
      if (hasNoInserts && spark.conf.get(DeltaSQLConf.MERGE_MATCHED_ONLY_ENABLED)) {
        "rightOuter"
      } else {
        "fullOuter"
      }
    } else if (notMatchedClauses.isEmpty && notMatchedBySourceClauses.isEmpty) {
      "inner"
    } else if (notMatchedBySourceClauses.isEmpty) {
      "leftOuter"
    } else if (notMatchedClauses.isEmpty) {
      "rightOuter"
    } else {
      "fullOuter"
    }

    logDebug(s"""writeAllChanges using $joinType join:
                |  source.output: ${source.outputSet}
                |  target.output: ${target.outputSet}
                |  condition: $condition
                |  newTarget.output: ${newTarget.outputSet}
       """.stripMargin)

    // UDFs to update metrics
    // Make UDFs that appear in the custom join processor node deterministic, as they always
    // return true and update a metric. Catalyst precludes non-deterministic UDFs that are not
    // allowed outside a very specific set of Catalyst nodes (Project, Filter, Window, Aggregate).
    val incrUpdatedCountExpr =
      metricUpdateExpr("numTargetRowsUpdated", deterministic = true)
    val incrUpdatedMatchedCountExpr =
      metricUpdateExpr("numTargetRowsMatchedUpdated", deterministic = true)
    val incrUpdatedNotMatchedBySourceCountExpr =
      metricUpdateExpr("numTargetRowsNotMatchedBySourceUpdated", deterministic = true)
    val incrInsertedCountExpr =
      metricUpdateExpr("numTargetRowsInserted", deterministic = true)
    val incrNoopCountExpr =
      metricUpdateExpr("numTargetRowsCopied", deterministic = true)
    val incrDeletedCountExpr =
      metricUpdateExpr("numTargetRowsDeleted", deterministic = true)
    val incrDeletedMatchedCountExpr =
      metricUpdateExpr("numTargetRowsMatchedDeleted", deterministic = true)
    val incrDeletedNotMatchedBySourceCountExpr =
      metricUpdateExpr("numTargetRowsNotMatchedBySourceDeleted", deterministic = true)

    // Apply an outer join to find both, matches and non-matches. We are adding two boolean fields
    // with value `true`, one to each side of the join. Whether this field is null or not after
    // the outer join, will allow us to identify whether the resultant joined row was a
    // matched inner result or an unmatched result with null on one side.
    // We add row IDs to the targetDF if we have a delete-when-matched clause with duplicate
    // matches and CDC is enabled, and additionally add row IDs to the source if we also have an
    // insert clause. See above at isDeleteWithDuplicateMatchesAndCdc definition for more details.
    // Every helper column is attached under a name absent from both sides (see uniqueColumnName),
    // so it cannot replace a user column that the clause expressions still reference and it
    // resolves unambiguously on the joined plan.
    val sourcePlanDF = getMergeSource.df
    // Row tracking: the target's materialized row id and commit version columns ride along with
    // the target output columns, so rewritten rows keep their ids as they do on the CPU. Copied
    // rows keep both, updated rows keep the id and get a null commit version (the writer assigns
    // the new one), inserted rows get both null. Without row tracking the helper adds nothing.
    val (targetPlanDF, rowTrackingCols, rowTrackingUpdateExprs) =
      UpdateCommandShims.preserveRowTrackingColumns(
        Dataset.ofRows(spark, newTarget), deltaTxn.snapshot, Seq.empty, Seq.empty)
    targetOutputCols = targetOutputCols ++ rowTrackingCols
    // The processors rebuild their output attributes from this schema, and the Delta writer
    // recognises the row tracking columns by the field metadata the helper put on them, so the
    // metadata has to be carried; the columns are nullable because updates reset the version.
    outputRowSchema = rowTrackingCols.foldLeft(outputRowSchema) { (schema, attr) =>
      schema.add(StructField(attr.name, attr.dataType, nullable = true, attr.metadata))
    }
    val rowTrackingInsertExprs: Seq[Expression] =
      rowTrackingCols.map(attr => Literal(null, attr.dataType))
    val userColumns = sourcePlanDF.columns.toSeq ++ targetPlanDF.columns.toSeq
    val sourceRowPresentCol = uniqueColumnName(SOURCE_ROW_PRESENT_COL, userColumns)
    val targetRowPresentCol =
      uniqueColumnName(TARGET_ROW_PRESENT_COL, userColumns :+ sourceRowPresentCol)
    val taken = userColumns ++ Seq(sourceRowPresentCol, targetRowPresentCol)
    val dedupTargetRowIdCol = uniqueColumnName(TARGET_ROW_ID_COL, taken)
    val dedupSourceRowIdCol = uniqueColumnName(SOURCE_ROW_ID_COL, taken :+ dedupTargetRowIdCol)
    var sourceDF = sourcePlanDF
        .withColumn(sourceRowPresentCol, makeMetricUpdateUDF("numSourceRowsInSecondScan"))
    var targetDF = targetPlanDF.withColumn(targetRowPresentCol, lit(true))
    // Without the unmodified rows (deletion vectors) the write emits only the pairs that take a
    // WHEN MATCHED action, at most one per target row here (the merge processor drops the
    // others), so only a copy-on-write write keeps one pair per target row explicitly.
    val keepOnePairPerTargetRow = hasNonEffectiveDuplicateMatches && writeUnmodifiedRows
    if (isDeleteWithDuplicateMatchesAndCdc) {
      targetDF = targetDF.withColumn(dedupTargetRowIdCol, monotonically_increasing_id())
      if (notMatchedClauses.nonEmpty) { // insert clause
        sourceDF = sourceDF.withColumn(dedupSourceRowIdCol, monotonically_increasing_id())
      }
    } else if (keepOnePairPerTargetRow) {
      // Row ids on both sides identify the joined pairs of one target row for de-duplication.
      targetDF = targetDF.withColumn(dedupTargetRowIdCol, monotonically_increasing_id())
      sourceDF = sourceDF.withColumn(dedupSourceRowIdCol, monotonically_increasing_id())
    }
    val rawJoinedDF = sourceDF.join(targetDF, DFUDFShims.exprToColumn(condition), joinType)
    val filteredJoinedDF = if (writeUnmodifiedRows || joinType == "inner") {
      // An inner join (deletion vectors, only WHEN MATCHED clauses) yields only matched pairs,
      // and the merge processor drops those that take no action, so it needs no filter. Spark
      // would merge one into the join's condition, which the GPU join can partly evaluate for
      // every target row (see opaquePredicate).
      rawJoinedDF
    } else {
      val rowsToWrite = Or(
        generateFilterForModifiedRows(sourceRowPresentCol, Some(targetRowPresentCol),
          innerJoin = false),
        generateFilterForNewRows(targetRowPresentCol))
      rawJoinedDF.filter(DFUDFShims.exprToColumn(rowsToWrite))
    }
    val joinedDF = if (keepOnePairPerTargetRow) {
      // Some target rows matched several source rows on the ON condition, of which at most one
      // takes a WHEN MATCHED action (findTouchedFiles rejected the ambiguous cases). Keep one
      // joined pair per target row, preferring the pair that takes an action: the dropped pairs
      // hold source rows that are matched (so they must not be inserted) and take no action, and
      // when no pair takes an action the surviving one copies the target row unchanged. Source-only
      // and target-only rows form partitions of their own and pass through.
      val effective =
        effectivePairRank(targetRowPresentCol, sourceRowPresentCol, effectiveMatchPredicate)
      val rankCol = uniqueColumnName(DUPLICATE_MATCH_RANK_COL, rawJoinedDF.columns.toSeq)
      val onePairPerTargetRow = Window
          .partitionBy(col(dedupTargetRowIdCol),
            when(col(targetRowPresentCol).isNull, col(dedupSourceRowIdCol)))
          .orderBy(effective.desc)
      filteredJoinedDF
          .withColumn(rankCol, row_number().over(onePairPerTargetRow))
          .filter(col(rankCol) === lit(1))
          .drop(rankCol, dedupTargetRowIdCol, dedupSourceRowIdCol)
    } else {
      filteredJoinedDF
    }
    val joinedPlan = joinedDF.queryExecution.analyzed

    def resolveOnJoinedPlan(exprs: Seq[Expression]): Seq[Expression] = {
      tryResolveReferencesForExpressions(spark, exprs, joinedPlan)
    }

    // Databricks 17.0 and later accept non-deterministic expressions in the values of update and
    // insert actions (not in clause conditions, which the analysis rejects). Catalyst allows
    // such expressions in a fixed set of operators and the processor node is not one of them,
    // so each one is evaluated in a projection over the joined rows, under a generated name, and
    // the clause outputs reference the projected column (the written row and its CDC post-image
    // share it). The value is guarded by the rows the clause acts on, because the CPU command
    // evaluates an action value only on those rows: a guarded division under ANSI mode must not
    // fail on a joined pair that takes no action. The outputs bind against the projection's
    // output; resolving them on the joined plan passes the projected attribute through.
    val materializedValues = mutable.ArrayBuffer[NamedExpression]()
    def materializeNonDeterministic(
        exprs: Seq[Expression],
        takesClause: Expression,
        targetFields: Seq[StructField] = Nil): Seq[Expression] = exprs.zipWithIndex.map {
      case (e, i) if !e.deterministic =>
        // The value is evaluated here, before the clause output is typed, so an untyped NULL
        // for a schema-evolved nested field has to get its target type now.
        val resolved = resolveOnJoinedPlan(Seq(e)).head
        val typed = targetFields.lift(i).map(f => typeNullLiterals(resolved, f.dataType))
          .getOrElse(resolved)
        val existing = joinedPlan.output.map(_.name) ++ materializedValues.map(_.name)
        val alias = Alias(If(takesClause, typed, Literal(null, typed.dataType)),
          uniqueColumnName(NON_DETERMINISTIC_VALUE_COL, existing))()
        materializedValues += alias
        alias.toAttribute
      case (e, _) => e
    }

    // ==== Generate the expressions to process full-outer join output and generate target rows ====
    // If there are N columns in the target table, there will be N + 3 columns after processing
    // - N columns for target table
    // - ROW_DROPPED_COL to define whether the generated row should dropped or written
    // - INCR_ROW_COUNT_COL containing a UDF to update the output row row counter
    // - CDC_TYPE_COLUMN_NAME containing the type of change being performed in a particular row

    // To generate these N + 3 columns, we will generate N + 3 expressions and apply them to the
    // rows in the joinedDF. The CDC column will be either used for CDC generation or dropped before
    // performing the final write, and the other two will always be dropped after executing the
    // metrics UDF and filtering on ROW_DROPPED_COL.

    // We produce rows for both the main table data (with CDC_TYPE_COLUMN_NAME = CDC_TYPE_NOT_CDC),
    // and rows for the CDC data which will be output to CDCReader.CDC_LOCATION.
    // See [[CDCReader]] for general details on how partitioning on the CDC type column works.

    // In the following functions `updateOutput`, `deleteOutput` and `insertOutput`, we
    // produce a Seq[Expression] for each intended output row.
    // Depending on the clause and whether CDC is enabled, we output between 0 and 3 rows, as a
    // Seq[Seq[Expression]]

    // There is one corner case outlined above at isDeleteWithDuplicateMatchesAndCdc definition.
    // When we have a delete-ONLY merge with duplicate matches we have N + 4 columns:
    // N target cols, TARGET_ROW_ID_COL, ROW_DROPPED_COL, INCR_ROW_COUNT_COL, CDC_TYPE_COLUMN_NAME
    // When we have a delete-when-matched merge with duplicate matches + an insert clause, we have
    // N + 5 columns:
    // N target cols, TARGET_ROW_ID_COL, SOURCE_ROW_ID_COL, ROW_DROPPED_COL, INCR_ROW_COUNT_COL,
    // CDC_TYPE_COLUMN_NAME
    // These ROW_ID_COL will always be dropped before the final write.

    // The row ID columns that every output of a target row carries after the target columns: the
    // copied and deleted rows and, with NOT MATCHED BY SOURCE UPDATE, the updated rows.
    val targetRowIdOutputCols: Seq[NamedExpression] = if (isDeleteWithDuplicateMatchesAndCdc) {
      outputRowSchema = outputRowSchema.add(dedupTargetRowIdCol, DataTypes.LongType)
      if (notMatchedClauses.nonEmpty) { // there is an insert clause, make SRC_ROW_ID_COL=null
        outputRowSchema = outputRowSchema.add(dedupSourceRowIdCol, DataTypes.LongType)
        // Typed: the GPU processor concatenates this output with the insert output, which
        // carries the source row id as a long; an untyped null literal makes the types differ.
        Seq(UnresolvedAttribute(dedupTargetRowIdCol),
          Alias(Literal(null, LongType), dedupSourceRowIdCol)())
      } else {
        Seq(UnresolvedAttribute(dedupTargetRowIdCol))
      }
    } else {
      Nil
    }
    targetOutputCols = targetOutputCols ++ targetRowIdOutputCols

    // ROW_DROPPED_COL is the first control column every clause output appends after the target
    // output columns, whether or not it is part of outputRowSchema (it is only with CDC). The
    // processors read it by this position rather than by name, so a user column that happens to
    // carry the name cannot be mistaken for it.
    val rowDroppedColumnIndex = targetOutputCols.size

    // When the unmodified rows stay in place (persistent deletion vectors) and there is no CDC,
    // every target row that is copied or deleted is dropped from the output, so its values are
    // never written. Typed nulls stand in for them, and addMergeJoinProcessor reads only the
    // columns the processor's expressions use, so the other target columns stay out of the scan
    // and the join's shuffle. A null the GPU cannot produce (for example a VARIANT) would move the
    // whole processor to the CPU, so such a column keeps its value and is still read.
    val droppedTargetRowsNeedNoValues = !writeUnmodifiedRows && !cdcEnabled
    val droppedTargetOutputCols: Seq[Expression] = if (droppedTargetRowsNeedNoValues) {
      targetOutputCols.map { c =>
        val typedNull = Literal(null, c.dataType)
        val meta = GpuOverrides.wrapExpr(typedNull, rapidsConf, None)
        meta.tagForGpu()
        if (meta.canExprTreeBeReplaced) typedNull else c
      }
    } else {
      targetOutputCols
    }

    if (cdcEnabled) {
      outputRowSchema = outputRowSchema
          .add(ROW_DROPPED_COL, DataTypes.BooleanType)
          .add(INCR_ROW_COUNT_COL, DataTypes.BooleanType)
          .add(CDC_TYPE_COLUMN_NAME, DataTypes.StringType)
    }

    def updateOutput(
        updateExprs: Seq[Expression],
        incrMetricExpr: Expression): Seq[Seq[Expression]] = {
      // Generate update expressions and set ROW_DELETED_COL = false and
      // CDC_TYPE_COLUMN_NAME = CDC_TYPE_NOT_CDC
      // Schema evolution gives a column that the clause does not set an untyped NULL. The GPU
      // processor concatenates this output with outputs that carry the column's real type, so
      // the NULL is typed with the target column's type. The updated row keeps its row IDs, so
      // that its pre and post images line up with the other outputs' columns.
      val withRowIds = updateExprs ++ targetRowIdOutputCols
      val typedUpdateExprs = withRowIds.zip(outputRowSchema.fields).map {
        case (e, field) => typeNullLiterals(e, field.dataType)
      } ++ withRowIds.drop(outputRowSchema.fields.length)
      val mainDataOutput = typedUpdateExprs :+ FalseLiteral :+ incrMetricExpr :+
          CDC_TYPE_NOT_CDC_LITERAL
      val exprs = if (cdcEnabled) {
        // For update preimage, we have do a no-op copy with ROW_DELETED_COL = false and
        // CDC_TYPE_COLUMN_NAME = CDC_TYPE_UPDATE_PREIMAGE and INCR_ROW_COUNT_COL as a no-op
        // (because the metric will be incremented in `mainDataOutput`)
        val preImageOutput = targetOutputCols :+ FalseLiteral :+ TrueLiteral :+
            Literal(CDC_TYPE_UPDATE_PREIMAGE)
        // For update postimage, we have the same expressions as for mainDataOutput but with
        // INCR_ROW_COUNT_COL as a no-op (because the metric will be incremented in
        // `mainDataOutput`), and CDC_TYPE_COLUMN_NAME = CDC_TYPE_UPDATE_POSTIMAGE
        val postImageOutput = mainDataOutput.dropRight(2) :+ TrueLiteral :+
            Literal(CDC_TYPE_UPDATE_POSTIMAGE)
        Seq(mainDataOutput, preImageOutput, postImageOutput)
      } else {
        Seq(mainDataOutput)
      }
      exprs.map(resolveOnJoinedPlan)
    }

    def deleteOutput(incrMetricExpr: Expression): Seq[Seq[Expression]] = {
      // Generate expressions to set the ROW_DELETED_COL = true and CDC_TYPE_COLUMN_NAME =
      // CDC_TYPE_NOT_CDC
      val mainDataOutput = droppedTargetOutputCols :+ TrueLiteral :+ incrMetricExpr :+
          CDC_TYPE_NOT_CDC_LITERAL
      val exprs = if (cdcEnabled) {
        // For delete we do a no-op copy with ROW_DELETED_COL = false, INCR_ROW_COUNT_COL as a
        // no-op (because the metric will be incremented in `mainDataOutput`) and
        // CDC_TYPE_COLUMN_NAME = CDC_TYPE_DELETE
        val deleteCdcOutput = targetOutputCols :+ FalseLiteral :+ TrueLiteral :+
            Literal(CDC_TYPE_DELETE)
        Seq(mainDataOutput, deleteCdcOutput)
      } else {
        Seq(mainDataOutput)
      }
      exprs.map(resolveOnJoinedPlan)
    }

    def insertOutput(
        insertExprs: Seq[Expression],
        incrMetricExpr: Expression): Seq[Seq[Expression]] = {
      // Generate insert expressions and set ROW_DELETED_COL = false and
      // CDC_TYPE_COLUMN_NAME = CDC_TYPE_NOT_CDC
      val mainDataOutput = resolveOnJoinedPlan(
        if (isDeleteWithDuplicateMatchesAndCdc) {
          // Must be delete-when-matched merge with duplicate matches + insert clause
          // Therefore we must keep the target row id and source row id. Since this is a not-matched
          // clause we know the target row-id will be null. See above at
          // isDeleteWithDuplicateMatchesAndCdc definition for more details.
          insertExprs :+
              Alias(Literal(null, LongType), dedupTargetRowIdCol)() :+
              UnresolvedAttribute(dedupSourceRowIdCol) :+
              FalseLiteral :+ incrMetricExpr :+ CDC_TYPE_NOT_CDC_LITERAL
        } else {
          insertExprs :+ FalseLiteral :+ incrMetricExpr :+ CDC_TYPE_NOT_CDC_LITERAL
        }
      )
      if (cdcEnabled) {
        // For insert we have the same expressions as for mainDataOutput, but with
        // INCR_ROW_COUNT_COL as a no-op (because the metric will be incremented in
        // `mainDataOutput`), and CDC_TYPE_COLUMN_NAME = CDC_TYPE_INSERT
        val insertCdcOutput = mainDataOutput.dropRight(2) :+ TrueLiteral :+ Literal(CDC_TYPE_INSERT)
        Seq(mainDataOutput, insertCdcOutput)
      } else {
        Seq(mainDataOutput)
      }
    }

    def clauseOutput(clause: DeltaMergeIntoClause, routing: Expression): Seq[Seq[Expression]] =
      clause match {
      case u: DeltaMergeIntoMatchedUpdateClause =>
        updateOutput(materializeNonDeterministic(u.resolvedActions.map(_.expr), routing,
            outputRowSchema.fields.toSeq) ++
            rowTrackingUpdateExprs,
          And(incrUpdatedCountExpr, incrUpdatedMatchedCountExpr))
      case _: DeltaMergeIntoMatchedDeleteClause =>
        deleteOutput(And(incrDeletedCountExpr, incrDeletedMatchedCountExpr))
      case i: DeltaMergeIntoNotMatchedClause =>
        insertOutput(materializeNonDeterministic(i.resolvedActions.map(_.expr), routing) ++
            rowTrackingInsertExprs,
          incrInsertedCountExpr)
      case u: DeltaMergeIntoNotMatchedBySourceUpdateClause =>
        updateOutput(materializeNonDeterministic(u.resolvedActions.map(_.expr), routing,
            outputRowSchema.fields.toSeq) ++
            rowTrackingUpdateExprs,
          And(incrUpdatedCountExpr, incrUpdatedNotMatchedBySourceCountExpr))
      case _: DeltaMergeIntoNotMatchedBySourceDeleteClause =>
        deleteOutput(And(incrDeletedCountExpr, incrDeletedNotMatchedBySourceCountExpr))
      case other =>
        throw new IllegalArgumentException(s"Unsupported merge clause: ${other.getClass.getName}")
    }

    def clauseCondition(clause: DeltaMergeIntoClause): Expression = {
      // if condition is None, then expression always evaluates to true
      val condExpr = clause.condition.getOrElse(TrueLiteral)
      resolveOnJoinedPlan(Seq(condExpr)).head
    }

    val targetRowHasNoMatch =
      resolveOnJoinedPlan(Seq(IsNull(UnresolvedAttribute(sourceRowPresentCol)))).head
    val sourceRowHasNoMatch =
      resolveOnJoinedPlan(Seq(IsNull(UnresolvedAttribute(targetRowPresentCol)))).head
    val matchedRow = And(Not(targetRowHasNoMatch), Not(sourceRowHasNoMatch))
    val matchedConditions = matchedClauses.map(clauseCondition)
    val matchedOutputs = matchedClauses.zipWithIndex.map { case (clause, i) =>
      clauseOutput(clause, clauseRouting(matchedRow, matchedConditions, i))
    }
    val notMatchedConditions = notMatchedClauses.map(clauseCondition)
    val notMatchedOutputs = notMatchedClauses.zipWithIndex.map { case (clause, i) =>
      clauseOutput(clause, clauseRouting(sourceRowHasNoMatch, notMatchedConditions, i))
    }
    val notMatchedBySourceConditions = notMatchedBySourceClauses.map(clauseCondition)
    val notMatchedBySourceOutputs = notMatchedBySourceClauses.zipWithIndex.map {
      case (clause, i) =>
        clauseOutput(clause, clauseRouting(targetRowHasNoMatch, notMatchedBySourceConditions, i))
    }
    val noopCopyOutput =
      if (writeUnmodifiedRows) {
        resolveOnJoinedPlan(targetOutputCols :+ FalseLiteral :+ incrNoopCountExpr :+
            CDC_TYPE_NOT_CDC_LITERAL)
      } else {
        resolveOnJoinedPlan(droppedTargetOutputCols :+ TrueLiteral :+ TrueLiteral :+
            CDC_TYPE_NOT_CDC_LITERAL)
      }
    val deleteRowOutput =
      resolveOnJoinedPlan(droppedTargetOutputCols :+ TrueLiteral :+ TrueLiteral :+
          CDC_TYPE_NOT_CDC_LITERAL)
    val processorInputPlan = if (materializedValues.isEmpty) {
      joinedPlan
    } else {
      Project(joinedPlan.output ++ materializedValues, joinedPlan)
    }
    var outputDF = addMergeJoinProcessor(spark, processorInputPlan, outputRowSchema,
      targetRowHasNoMatch = targetRowHasNoMatch,
      sourceRowHasNoMatch = sourceRowHasNoMatch,
      matchedConditions = matchedConditions,
      matchedOutputs = matchedOutputs,
      notMatchedConditions = notMatchedConditions,
      notMatchedOutputs = notMatchedOutputs,
      notMatchedBySourceConditions = notMatchedBySourceConditions,
      notMatchedBySourceOutputs = notMatchedBySourceOutputs,
      noopCopyOutput = noopCopyOutput,
      deleteRowOutput = deleteRowOutput,
      rowDroppedColumnIndex = rowDroppedColumnIndex)

    // The two control columns are part of the output only with CDC. They are the last attributes
    // carrying those names, so dropping them by attribute leaves a user column of the same name in
    // place, where dropping by name would remove that column as well.
    def dropControlColumns(df: DataFrame): DataFrame = if (!cdcEnabled) {
      df
    } else {
      val output = df.queryExecution.analyzed.output
      Seq(ROW_DROPPED_COL, INCR_ROW_COUNT_COL)
          .flatMap(name => output.reverse.find(_.name == name))
          .foldLeft(df)((d, attr) => d.drop(DFUDFShims.exprToColumn(attr)))
    }

    if (isDeleteWithDuplicateMatchesAndCdc) {
      // When we have a delete when matched clause with duplicate matches we have to remove
      // duplicate CDC rows. This scenario is further explained at
      // isDeleteWithDuplicateMatchesAndCdc definition.

      // To remove duplicate CDC rows generated by the duplicate matches we dedupe by
      // TARGET_ROW_ID_COL and CDC_TYPE_COLUMN_NAME since there should only be one CDC delete row
      // per target row, while a NOT MATCHED BY SOURCE UPDATE writes the row and its pre and post
      // images. When there is an insert clause in addition to the delete clause we additionally
      // dedupe by SOURCE_ROW_ID_COL to avoid dropping valid duplicate inserted rows and their
      // corresponding CDC rows.
      val columnsToDedupeBy = if (notMatchedClauses.nonEmpty) { // insert clause
        Seq(dedupTargetRowIdCol, dedupSourceRowIdCol, CDC_TYPE_COLUMN_NAME)
      } else {
        Seq(dedupTargetRowIdCol, CDC_TYPE_COLUMN_NAME)
      }
      outputDF = dropControlColumns(outputDF.dropDuplicates(columnsToDedupeBy))
          .drop(dedupTargetRowIdCol, dedupSourceRowIdCol)
    } else {
      outputDF = dropControlColumns(outputDF)
    }

    logDebug("writeAllChanges: join output plan:\n" + outputDF.queryExecution)

    // Write to Delta
    val newFiles = deltaTxn
        .writeFiles(repartitionIfNeeded(spark, outputDF, deltaTxn.metadata.partitionColumns))

    // Update metrics
    val (addedBytes, addedPartitions) = totalBytesAndDistinctPartitionValues(newFiles)
    metrics("numTargetFilesAdded") += newFiles.count(_.isInstanceOf[AddFile])
    metrics("numTargetChangeFilesAdded") += newFiles.count(_.isInstanceOf[AddCDCFile])
    metrics("numTargetChangeFileBytes") += newFiles.collect{ case f: AddCDCFile => f.size }.sum
    metrics("numTargetBytesAdded") += addedBytes
    metrics("numTargetPartitionsAddedTo") += addedPartitions
    if (multipleMatchDeleteOnlyOvercount.isDefined) {
      // Compensate for counting duplicates during the query.
      val actualRowsDeleted =
        metrics("numTargetRowsDeleted").value - multipleMatchDeleteOnlyOvercount.get
      assert(actualRowsDeleted >= 0)
      metrics("numTargetRowsDeleted").set(actualRowsDeleted)
      val actualRowsMatchedDeleted =
        metrics("numTargetRowsMatchedDeleted").value - multipleMatchDeleteOnlyOvercount.get
      assert(actualRowsMatchedDeleted >= 0)
      metrics("numTargetRowsMatchedDeleted").set(actualRowsMatchedDeleted)
    }

    newFiles
  }

  private def addMergeJoinProcessor(
      spark: SparkSession,
      inputPlan: LogicalPlan,
      outputRowSchema: StructType,
      targetRowHasNoMatch: Expression,
      sourceRowHasNoMatch: Expression,
      matchedConditions: Seq[Expression],
      matchedOutputs: Seq[Seq[Seq[Expression]]],
      notMatchedConditions: Seq[Expression],
      notMatchedOutputs: Seq[Seq[Seq[Expression]]],
      notMatchedBySourceConditions: Seq[Expression],
      notMatchedBySourceOutputs: Seq[Seq[Seq[Expression]]],
      noopCopyOutput: Seq[Expression],
      deleteRowOutput: Seq[Expression],
      rowDroppedColumnIndex: Int): Dataset[Row] = {
    def wrap(e: Expression): BaseExprMeta[Expression] = {
      GpuOverrides.wrapExpr(e, rapidsConf, None)
    }
    // Every expression the processor evaluates, in the order its explain output lists them.
    val processorExprs = Seq(targetRowHasNoMatch, sourceRowHasNoMatch) ++
        matchedConditions ++ matchedOutputs.flatten.flatten ++
        notMatchedConditions ++ notMatchedOutputs.flatten.flatten ++
        notMatchedBySourceConditions ++ notMatchedBySourceOutputs.flatten.flatten ++
        noopCopyOutput ++ deleteRowOutput
    // Both the GPU node and the CPU fallback below read this plan.
    val joinedPlan = GpuMergeIntoCommand.pruneMergeProcessorInput(inputPlan, processorExprs)

    val allMetas = processorExprs.map(wrap)
    allMetas.foreach(_.tagForGpu())
    val canReplace = allMetas.forall(_.canExprTreeBeReplaced) && rapidsConf.isOperatorEnabled(
      "spark.cudf.sql.exec.RapidsProcessDeltaMergeJoinExec", false, false)
    if (rapidsConf.shouldExplainAll || (rapidsConf.shouldExplain && !canReplace)) {
      val exprExplains = allMetas.map(_.explain(rapidsConf.shouldExplainAll))
      val execWorkInfo = if (canReplace) {
        "will run on GPU"
      } else {
        "cannot run on GPU because not all merge processing expressions can be replaced"
      }
      logWarning(s"<RapidsProcessDeltaMergeJoinExec> $execWorkInfo:\n" +
          s"  ${exprExplains.mkString("  ")}")
    }

    if (canReplace) {
      val processedJoinPlan = RapidsProcessDeltaMergeJoin(
        joinedPlan,
        toAttributes(outputRowSchema),
        targetRowHasNoMatch = targetRowHasNoMatch,
        sourceRowHasNoMatch = sourceRowHasNoMatch,
        matchedConditions = matchedConditions,
        matchedOutputs = matchedOutputs,
        notMatchedConditions = notMatchedConditions,
        notMatchedOutputs = notMatchedOutputs,
        notMatchedBySourceConditions = notMatchedBySourceConditions,
        notMatchedBySourceOutputs = notMatchedBySourceOutputs,
        noopCopyOutput = noopCopyOutput,
        deleteRowOutput = deleteRowOutput,
        rowDroppedColumnIndex = Some(rowDroppedColumnIndex))
      Dataset.ofRows(spark, processedJoinPlan)
    } else {
      val joinedRowEncoder = ExpressionEncoder(RowEncoder.encoderFor(joinedPlan.schema))
      val outputRowEncoder = ExpressionEncoder(RowEncoder.encoderFor(outputRowSchema)).
        resolveAndBind()

      val processor = new JoinedRowProcessor(
        targetRowHasNoMatch = targetRowHasNoMatch,
        sourceRowHasNoMatch = sourceRowHasNoMatch,
        matchedConditions = matchedConditions,
        matchedOutputs = matchedOutputs,
        notMatchedConditions = notMatchedConditions,
        notMatchedOutputs = notMatchedOutputs,
        notMatchedBySourceConditions = notMatchedBySourceConditions,
        notMatchedBySourceOutputs = notMatchedBySourceOutputs,
        noopCopyOutput = noopCopyOutput,
        deleteRowOutput = deleteRowOutput,
        joinedAttributes = joinedPlan.output,
        joinedRowEncoder = joinedRowEncoder,
        outputRowEncoder = outputRowEncoder,
        rowDroppedColumnIndex = rowDroppedColumnIndex)

      Dataset.ofRows(spark, joinedPlan).mapPartitions(processor.processPartition)(outputRowEncoder)
    }
  }

  /**
   * Build a new logical plan using the given `files` that has the same output columns (exprIds)
   * as the `target` logical plan, so that existing update/insert expressions can be applied
   * on this new plan.
   */
  private def buildTargetPlanWithFiles(
      deltaTxn: OptimisticTransaction,
      files: Seq[AddFile]): LogicalPlan = {
    val targetOutputCols = getTargetOutputCols(deltaTxn)
    val targetOutputColsMap = {
      val colsMap: Map[String, NamedExpression] = targetOutputCols.view
          .map(col => col.name -> col).toMap
      if (conf.caseSensitiveAnalysis) {
        colsMap
      } else {
        CaseInsensitiveMap(colsMap)
      }
    }

    val plan = {
      // We have to do surgery to use the attributes from `targetOutputCols` to scan the table.
      // In cases of schema evolution, they may not be the same type as the original attributes.
      val original =
      deltaTxn.deltaLog.createDataFrame(deltaTxn.snapshot, files).queryExecution.analyzed
      val transformed = original.transform {
        case r: LogicalRelation =>
          r.copy(
            output = targetOutputCols.collect { case a: AttributeReference => a })
      }

      // In case of schema evolution & column mapping, we would also need to rebuild the file format
      // because under column mapping, the reference schema within DeltaParquetFileFormat
      // that is used to populate metadata needs to be updated
      if (deltaTxn.metadata.columnMappingMode != NoMapping) {
        val updatedFileFormat = deltaTxn.deltaLog.fileFormat(
          deltaTxn.deltaLog.unsafeVolatileSnapshot.protocol, deltaTxn.metadata)
        DeltaTableUtils.replaceFileFormat(transformed, updatedFileFormat)
      } else {
        transformed
      }
    }

    // For each plan output column, find the corresponding target output column (by name) and
    // create an alias
    val aliases = plan.output.map {
      case newAttrib: AttributeReference =>
        val existingTargetAttrib = targetOutputColsMap.get(newAttrib.name)
            .getOrElse {
              throw new AnalysisException(
                s"Could not find ${newAttrib.name} among the existing target output " +
                  targetOutputCols.mkString(","))
            }.asInstanceOf[AttributeReference]

        if (existingTargetAttrib.exprId == newAttrib.exprId) {
          // It's not valid to alias an expression to its own exprId (this is considered a
          // non-unique exprId by the analyzer), so we just use the attribute directly.
          newAttrib
        } else {
          Alias(newAttrib, existingTargetAttrib.name)(exprId = existingTargetAttrib.exprId)
        }
    }

    Project(aliases, plan)
  }

  /** Expressions to increment SQL metrics */
  private def makeMetricUpdateUDF(name: String, deterministic: Boolean = false): Column = {
    // only capture the needed metric in a local variable
    val metric = metrics(name)
    var u = DeltaUDF.boolean(new GpuDeltaMetricUpdateUDF(metric))
    if (!deterministic) {
      u = u.asNondeterministic()
    }
    u()
  }

  @nowarn("cat=deprecation")
  private def metricUpdateExpr(name: String, deterministic: Boolean): Expression = {
    makeMetricUpdateUDF(name, deterministic).expr
  }

  /**
   * Gives an untyped NULL literal the type of the target column it is written to. A partial
   * update of a struct column that schema evolution extended carries the same untyped NULL for
   * the new nested field, inside the struct constructor, so the struct's fields are typed too.
   */
  private def typeNullLiterals(expr: Expression, dataType: DataType): Expression =
    (expr, dataType) match {
      case (l: Literal, _) if l.value == null && l.dataType == NullType =>
        Literal(null, dataType)
      case (struct: CreateNamedStruct, structType: StructType) =>
        val typedChildren = struct.children.grouped(2).flatMap {
          case Seq(name, value) =>
            val fieldType = structType.fields.find(_.name == name.toString).map(_.dataType)
            Seq(name, fieldType.map(typeNullLiterals(value, _)).getOrElse(value))
        }.toSeq
        CreateNamedStruct(typedChildren)
      case _ => expr
    }

  private def getTargetOutputCols(txn: OptimisticTransaction): Seq[NamedExpression] = {
    txn.metadata.schema.map { col =>
      targetOutputAttributesMap
          .get(col.name)
          .map { a =>
            AttributeReference(col.name, col.dataType, col.nullable)(a.exprId)
          }
          .getOrElse(Alias(Literal(null, col.dataType), col.name)()
          )
    }
  }

  /**
   * Repartitions the output DataFrame by the partition columns if table is partitioned
   * and `merge.repartitionBeforeWrite.enabled` is set to true.
   */
  protected def repartitionIfNeeded(
      spark: SparkSession,
      df: DataFrame,
      partitionColumns: Seq[String]): DataFrame = {
    if (partitionColumns.nonEmpty && spark.conf.get(DeltaSQLConf.MERGE_REPARTITION_BEFORE_WRITE)) {
      df.repartition(partitionColumns.map(col): _*)
    } else {
      df
    }
  }

  /**
   * Execute the given `thunk` and return its result while recording the time taken to do it.
   *
   * @param sqlMetricName name of SQL metric to update with the time taken by the thunk
   * @param thunk the code to execute
   */
  private def recordMergeOperation[A](sqlMetricName: String)(thunk: => A): A = {
    val startTimeNs = System.nanoTime()
    val r = thunk
    val timeTakenMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startTimeNs)
    if (sqlMetricName != null && timeTakenMs > 0) {
      metrics(sqlMetricName) += timeTakenMs
    }
    r
  }
}

object GpuMergeIntoCommand {
  /**
   * Spark UI will track all normal accumulators along with Spark tasks to show them on Web UI.
   * However, the accumulator used by `MergeIntoCommand` can store a very large value since it
   * tracks all files that need to be rewritten. We should ask Spark UI to not remember it,
   * otherwise, the UI data may consume lots of memory. Hence, we use the prefix `internal.metrics.`
   * to make this accumulator become an internal accumulator, so that it will not be tracked by
   * Spark UI.
   */
  val TOUCHED_FILES_ACCUM_NAME = "internal.metrics.MergeIntoDelta.touchedFiles"

  val ROW_ID_COL = "_row_id_"
  val TARGET_ROW_ID_COL = "_target_row_id_"
  val SOURCE_ROW_ID_COL = "_source_row_id_"
  val FILE_NAME_COL = "_file_name_"
  val FILE_ID_COL = "_file_id_"
  // The name of the RDD of the deletion vectors that discovery builds, shown in the Spark UI.
  val DISCOVERY_DELETION_VECTORS_RDD_NAME = "mergeDiscoveryDeletionVectors"
  val SOURCE_ROW_PRESENT_COL = "_source_row_present_"
  val TARGET_ROW_PRESENT_COL = "_target_row_present_"
  val DUPLICATE_MATCH_RANK_COL = "_duplicate_match_rank_"
  val NON_DETERMINISTIC_VALUE_COL = "_non_deterministic_value_"
  val ROW_DROPPED_COL = GpuDeltaMergeConstants.ROW_DROPPED_COL
  val INCR_ROW_COUNT_COL = "_incr_row_count_"

  // Some Delta versions use Literal(null) which translates to a literal of NullType instead
  // of the Literal(null, StringType) which is needed, so using a fixed version here
  // rather than the version from Delta Lake.
  val CDC_TYPE_NOT_CDC_LITERAL = Literal(null, StringType)

  /**
   * The deletion vectors that MERGE discovery built: for every file with a joined row, the bitmap
   * of the rows a WHEN MATCHED or WHEN NOT MATCHED BY SOURCE clause modifies, persisted on the
   * executors until `writeDVs` writes them. `dvFileIds` are the IDs of the files with such rows.
   */
  private[rapids] case class DiscoveryDeletionVectors(
      matches: RDD[GpuDeletionVectorBitmapGenerator.MergeFileMatches],
      files: GpuDeletionVectorBitmapGenerator.CandidateFiles,
      dvFileIds: Seq[Int],
      nameToAddFileMap: Map[String, AddFile])

  /**
   * Whether a joined source/target row pair takes a WHEN MATCHED action. Databricks Runtime 16.0
   * and later report multiple matches only for source rows that satisfy the ON condition and at
   * least one WHEN MATCHED clause condition (an undefined condition is implicitly true); source
   * rows that match on ON alone take no action and do not make the target row ambiguous. The
   * predicate is NULL where no condition is true and one is NULL, which also takes no action.
   */
  private def effectiveMatchPredicate(
      matchedClauses: Seq[DeltaMergeIntoMatchedClause]): Expression = {
    if (matchedClauses.isEmpty) {
      Literal.FalseLiteral
    } else {
      clauseDisjunction(matchedClauses)
    }
  }

  /**
   * The disjunction of the conditions of `clauses`, which must not be empty; an undefined
   * condition is implicitly true.
   */
  private def clauseDisjunction(clauses: Seq[DeltaMergeIntoClause]): Expression =
    clauses.map(_.condition.getOrElse(Literal.TrueLiteral)).reduce[Expression](Or(_, _))

  /**
   * Whether a target-only row takes a WHEN NOT MATCHED BY SOURCE action: the condition of at least
   * one such clause is true. An undefined condition is implicitly true; a NULL condition takes no
   * action, as in the merge processor. Never NULL.
   */
  private def effectiveNotMatchedBySourcePredicate(
      notMatchedBySourceClauses: Seq[DeltaMergeIntoNotMatchedBySourceClause]): Expression = {
    if (notMatchedBySourceClauses.isEmpty) {
      Literal.FalseLiteral
    } else {
      notMatchedBySourceClauses
          .map(clause =>
            EqualNullSafe(clause.condition.getOrElse(Literal.TrueLiteral), Literal.TrueLiteral))
          .reduce[Expression](Or(_, _))
    }
  }

  /**
   * `value` for the rows where `guard` is true, and false for the others (also where `guard` is
   * NULL), evaluating `value` only for the rows where `guard` is true. Use it where `value` can
   * fail for the rows that `guard` excludes (an invalid cast under ANSI, say).
   *
   * `guard && value` does not ensure that, as a subexpression that `value` uses twice can be
   * computed for every row first:
   *  - Spark 4.0 rewrites `x BETWEEN a AND b` to use `x` once (RewriteWithExpression), and under
   *    AND or OR it computes `x` in a projection below, for every row: the cast of
   *    `CAST(c AS INT) BETWEEN 1 AND 10`, say. In a branch of a CASE WHEN it keeps `x` inline.
   *  - The GPU's common subexpression elimination treats GpuAnd and GpuOr as any other
   *    expression, so it can compute the cast of `CAST(c AS INT) > 0 AND CAST(c AS INT) < 10`
   *    once for every row. For a CASE WHEN with a value that has side effects (a cast that can
   *    fail under ANSI has), it considers only the first predicate.
   * The GPU CASE WHEN evaluates a value with side effects only for the rows that take its branch.
   * Spark's SimplifyConditionals turns a CASE WHEN into AND or OR only when its values are
   * literals, which `value` is not where it can fail.
   */
  private def onlyWhere(guard: Column, value: Column): Column =
    when(guard, value).otherwise(lit(false))

  /**
   * The rows that clause `index` of a kind acts on: the row kind, none of the earlier clauses of
   * that kind taken, and its own condition true. A NULL condition counts as false, as in the
   * merge processor. Each check is evaluated only for the rows that pass the ones before it (see
   * `onlyWhere`), as the processor does, since a condition can fail for the rows of another kind.
   *
   * @param rowKind true for the rows of the clauses' kind (matched, not matched, or not matched
   *                by source); never NULL
   * @param conditions the resolved conditions of the clauses of that kind, in order
   */
  private def clauseRouting(
      rowKind: Expression,
      conditions: Seq[Expression],
      index: Int): Expression = {
    val notTaken = conditions.take(index).map(c => Not(EqualNullSafe(c, Literal.TrueLiteral)))
    (rowKind +: notTaken :+ EqualNullSafe(conditions(index), Literal.TrueLiteral)).reduceRight {
      (guard, rest) => CaseWhen(Seq((guard, rest)), Some(Literal.FalseLiteral))
    }
  }

  /**
   * True for the joined rows with a source row (where `sourceRowPresent` is not NULL), and for
   * the target-only rows `notMatchedBySourcePredicate`, evaluated only for them (see `onlyWhere`).
   */
  private def pairOrNotMatchedBySource(
      sourceRowPresent: Column,
      notMatchedBySourcePredicate: Expression): Column =
    sourceRowPresent.isNotNull || onlyWhere(sourceRowPresent.isNull,
      DFUDFShims.exprToColumn(notMatchedBySourcePredicate))

  /**
   * 1 for a joined pair that takes a WHEN MATCHED action, 0 for the other rows, by which the
   * windows that keep one pair per target row order its rows. The WHEN MATCHED conditions are
   * evaluated only for the pairs (see `onlyWhere`), as they can fail for the other rows.
   *
   * @param targetRowPresentCol a column of the target that is true for every target row
   * @param sourceRowPresentCol a column of the source that is true for every source row
   * @param effectiveMatchPredicate true for a pair that takes a WHEN MATCHED action
   */
  private def effectivePairRank(
      targetRowPresentCol: String,
      sourceRowPresentCol: String,
      effectiveMatchPredicate: Expression): Column =
    when(onlyWhere(col(targetRowPresentCol).isNotNull && col(sourceRowPresentCol).isNotNull,
      DFUDFShims.exprToColumn(effectiveMatchPredicate)), lit(1)).otherwise(lit(0))

  /**
   * `predicate` behind a nondeterministic identity UDF. Spark merges only deterministic predicates
   * of a filter above an inner join into the join's condition, so a filter that guards clause
   * conditions with this (see `onlyWhere`) stays a filter. In the join's condition, the GPU join
   * would evaluate the parts that it cannot compile for every row of a side before joining, so a
   * WHEN MATCHED condition for target rows without a match too, where it can fail (an invalid cast
   * under ANSI, say).
   *
   * A nondeterministic filter is not retried on a GPU out-of-memory error, so this is used only
   * for the inner join that builds the deletion vectors when discovery does not
   * (spark.cudf.sql.delta.merge.discoveryDeletionVectors.enabled=false). With
   * spark.cudf.sql.expression.ScalaUDF=false the UDF, and so the filter, runs on the CPU.
   */
  private def opaquePredicate(predicate: Column): Column =
    udf(new GpuDeltaNoopUDF()).asNondeterministic()(predicate)

  /**
   * The join of the source with the target on the merge condition by which a MERGE finds the rows
   * it changes. Without WHEN NOT MATCHED BY SOURCE clauses it is an inner join, and every joined
   * row is a matched pair. With them it is a right outer join that keeps the matched pairs and
   * only the target-only rows that take a WHEN NOT MATCHED BY SOURCE action: a target-only row
   * that takes none is copied unchanged and is its target row's only joined row, so neither the
   * touched files nor the multiple-match checks need it. `markerCol`, true on every source row,
   * tells the pairs from the target-only rows, also when every source column of a pair is NULL.
   *
   * @param markerCol a column name that neither side has
   * @param keepPairs false to drop the matched pairs too, when the caller needs only the
   *                  target-only rows; requires a WHEN NOT MATCHED BY SOURCE clause
   * @return the joined rows, and whether a joined row is a matched pair
   */
  private def discoveryJoin(
      sourceDF: DataFrame,
      targetDF: DataFrame,
      condition: Expression,
      notMatchedBySourceClauses: Seq[DeltaMergeIntoNotMatchedBySourceClause],
      markerCol: String,
      keepPairs: Boolean = true): (DataFrame, Column) = {
    require(keepPairs || notMatchedBySourceClauses.nonEmpty,
      "Only a MERGE with NOT MATCHED BY SOURCE clauses has target-only rows to keep")
    if (notMatchedBySourceClauses.isEmpty) {
      (sourceDF.join(targetDF, DFUDFShims.exprToColumn(condition), "inner"), lit(true))
    } else {
      val isMatchedPair = col(markerCol).isNotNull
      // The WHEN NOT MATCHED BY SOURCE conditions reference only the target. In a conjunct of
      // their own, Spark would push them below the join into the target scan, where they would
      // be evaluated for the matched rows too, and could fail there (an invalid cast under ANSI,
      // say) although the MERGE never evaluates them for a matched row. Guarded by the marker
      // (see pairOrNotMatchedBySource), they stay above the join and are evaluated only for the
      // target-only rows.
      val joined = sourceDF.withColumn(markerCol, lit(true))
          .join(targetDF, DFUDFShims.exprToColumn(condition), "right_outer")
          .filter(pairOrNotMatchedBySource(col(markerCol),
            effectiveNotMatchedBySourcePredicate(notMatchedBySourceClauses)))
      (if (keepPairs) joined else joined.filter(col(markerCol).isNull), isMatchedPair)
    }
  }

  /**
   * The filters by which a MERGE skips target files before joining them with the source, as
   * delta-io/delta#4236 does. `targetOnlyPredicates` are the conjuncts of the merge condition that
   * reference only the target. A file must be read only if one of its rows satisfies them, so that
   * it can match a source row, or satisfies the condition of a WHEN NOT MATCHED BY SOURCE clause,
   * which references only the target. With WHEN NOT MATCHED clauses, a matched row is read even
   * when no WHEN MATCHED clause changes it, so that the write does not insert its source row.
   * Without WHEN MATCHED and WHEN NOT MATCHED clauses a matched target row is not changed and its
   * source row is not inserted, so then only the latter counts, as it does when a conjunct of the
   * merge condition is the literal false, so that no row matches.
   */
  private def dataSkippingFilters(
      targetOnlyPredicates: Seq[Expression],
      matchedClauses: Seq[DeltaMergeIntoMatchedClause],
      notMatchedClauses: Seq[DeltaMergeIntoNotMatchedClause],
      notMatchedBySourceClauses: Seq[DeltaMergeIntoNotMatchedBySourceClause]): Seq[Expression] = {
    if (notMatchedBySourceClauses.isEmpty) {
      targetOnlyPredicates
    } else {
      val notMatchedBySourcePredicate = clauseDisjunction(notMatchedBySourceClauses)
      if (matchedClauses.isEmpty && notMatchedClauses.isEmpty ||
          targetOnlyPredicates.contains(Literal.FalseLiteral)) {
        // No matched row is read, or with a false conjunct in the ON condition none exists.
        Seq(notMatchedBySourcePredicate)
      } else if (targetOnlyPredicates.isEmpty) {
        // Any file can have a row that matches a source row, so none is skipped.
        Nil
      } else {
        Seq(Or(targetOnlyPredicates.reduce[Expression](And(_, _)), notMatchedBySourcePredicate))
      }
    }
  }

  /**
   * The merge processor's input, narrowed to the columns its expressions read.
   *
   * The processor node declares every input column as referenced, and the CPU fallback decodes
   * whole input rows, so without this projection Catalyst keeps every source and target column
   * through the join and both scans. The projection keeps the same attributes, so the expressions
   * bind as before; the optimizer pushes it through the filters, windows and the join into the
   * scans. When an expression is unresolved or reads a column the plan does not produce, the plan
   * is returned unchanged, so binding fails as it would without the projection.
   */
  private[rapids] def pruneMergeProcessorInput(
      plan: LogicalPlan,
      exprs: Seq[Expression]): LogicalPlan = {
    if (!exprs.forall(_.resolved)) {
      plan
    } else {
      val referenced = AttributeSet(exprs.flatMap(_.references))
      val kept = plan.output.filter(referenced.contains)
      if (kept.size == plan.output.size || !referenced.subsetOf(AttributeSet(kept))) {
        plan
      } else {
        Project(kept, plan)
      }
    }
  }

  /**
   * @param targetRowHasNoMatch   whether a joined row is a target row with no match in the source
   *                              table
   * @param sourceRowHasNoMatch   whether a joined row is a source row with no match in the target
   *                              table
   * @param matchedConditions     condition for each match clause
   * @param matchedOutputs        corresponding output for each match clause. for each clause, we
   *                              have 1-3 output rows, each of which is a sequence of expressions
   *                              to apply to the joined row
   * @param notMatchedConditions  condition for each not-matched clause
   * @param notMatchedOutputs     corresponding output for each not-matched clause. for each clause,
   *                              we have 1-2 output rows, each of which is a sequence of
   *                              expressions to apply to the joined row
   * @param notMatchedBySourceConditions  condition for each not-matched-by-source clause
   * @param notMatchedBySourceOutputs     corresponding output for each not-matched-by-source
   *                                      clause. for each clause, we have 1-3 output rows, each of
   *                                      which is a sequence of expressions to apply to the joined
   *                                      row
   * @param noopCopyOutput        no-op expression to copy a target row to the output
   * @param deleteRowOutput       expression to drop a row from the final output. this is used for
   *                              source rows that don't match any not-matched clauses
   * @param joinedAttributes      schema of our outer-joined dataframe
   * @param joinedRowEncoder      joinedDF row encoder
   * @param outputRowEncoder      final output row encoder
   * @param rowDroppedColumnIndex position of ROW_DROPPED_COL in every projected output row
   */
  class JoinedRowProcessor(
      targetRowHasNoMatch: Expression,
      sourceRowHasNoMatch: Expression,
      matchedConditions: Seq[Expression],
      matchedOutputs: Seq[Seq[Seq[Expression]]],
      notMatchedConditions: Seq[Expression],
      notMatchedOutputs: Seq[Seq[Seq[Expression]]],
      notMatchedBySourceConditions: Seq[Expression],
      notMatchedBySourceOutputs: Seq[Seq[Seq[Expression]]],
      noopCopyOutput: Seq[Expression],
      deleteRowOutput: Seq[Expression],
      joinedAttributes: Seq[Attribute],
      joinedRowEncoder: ExpressionEncoder[Row],
      outputRowEncoder: ExpressionEncoder[Row],
      rowDroppedColumnIndex: Int) extends Serializable {

    private def generateProjection(exprs: Seq[Expression]): UnsafeProjection = {
      UnsafeProjection.create(exprs, joinedAttributes)
    }

    private def generatePredicate(expr: Expression): BasePredicate = {
      GeneratePredicate.generate(expr, joinedAttributes)
    }

    def processPartition(rowIterator: Iterator[Row]): Iterator[Row] = {

      val targetRowHasNoMatchPred = generatePredicate(targetRowHasNoMatch)
      val sourceRowHasNoMatchPred = generatePredicate(sourceRowHasNoMatch)
      val matchedPreds = matchedConditions.map(generatePredicate)
      val matchedProjs = matchedOutputs.map(_.map(generateProjection))
      val notMatchedPreds = notMatchedConditions.map(generatePredicate)
      val notMatchedProjs = notMatchedOutputs.map(_.map(generateProjection))
      val notMatchedBySourcePreds = notMatchedBySourceConditions.map(generatePredicate)
      val notMatchedBySourceProjs = notMatchedBySourceOutputs.map(_.map(generateProjection))
      val noopCopyProj = generateProjection(noopCopyOutput)
      val deleteRowProj = generateProjection(deleteRowOutput)
      val outputProj = UnsafeProjection.create(outputRowEncoder.schema)

      // ROW_DROPPED_COL sits right after the target output columns in every projected row,
      // whether or not it is part of outputRowEncoder.schema (it is only with CDC).
      def shouldDeleteRow(row: InternalRow): Boolean = row.getBoolean(rowDroppedColumnIndex)

      def processRow(inputRow: InternalRow): Iterator[InternalRow] = {
        // Identify which set of clauses to execute: matched, not-matched or not-matched-by-source
        val (predicates, projections, noopAction) = if (targetRowHasNoMatchPred.eval(inputRow)) {
          // Target row did not match any source row, so update the target row.
          (notMatchedBySourcePreds, notMatchedBySourceProjs, noopCopyProj)
        } else if (sourceRowHasNoMatchPred.eval(inputRow)) {
          // Source row did not match with any target row, so insert the new source row
          (notMatchedPreds, notMatchedProjs, deleteRowProj)
        } else {
          // Source row matched with target row, so update the target row
          (matchedPreds, matchedProjs, noopCopyProj)
        }

        // find (predicate, projection) pair whose predicate satisfies inputRow
        val pair = (predicates zip projections).find {
          case (predicate, _) => predicate.eval(inputRow)
        }

        pair match {
          case Some((_, projections)) =>
            projections.map(_.apply(inputRow)).iterator
          case None => Iterator(noopAction.apply(inputRow))
        }
      }

      val toRow = joinedRowEncoder.createSerializer()
      val fromRow = outputRowEncoder.createDeserializer()
      rowIterator
          .map(toRow)
          .flatMap(processRow)
          .filter(!shouldDeleteRow(_))
          .map { notDeletedInternalRow =>
            fromRow(outputProj(notDeletedInternalRow))
          }
    }
  }

  /** Count the number of distinct partition values among the AddFiles in the given set. */
  def totalBytesAndDistinctPartitionValues(files: Seq[FileAction]): (Long, Int) = {
    val distinctValues = new mutable.HashSet[Map[String, String]]()
    var bytes = 0L
    val iter = files.collect { case a: AddFile => a }.iterator
    while (iter.hasNext) {
      val file = iter.next()
      distinctValues += file.partitionValues
      bytes += file.size
    }
    // If the only distinct value map is an empty map, then it must be an unpartitioned table.
    // Return 0 in that case.
    val numDistinctValues =
    if (distinctValues.size == 1 && distinctValues.head.isEmpty) 0 else distinctValues.size
    (bytes, numDistinctValues)
  }
}
