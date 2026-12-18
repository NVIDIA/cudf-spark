/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Portions of this class have been taken from DeltaTableV2 class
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

package com.nvidia.spark.rapids.delta

import com.databricks.sql.transaction.tahoe.{DeltaConfigs, DeltaOptions}
import com.databricks.sql.transaction.tahoe.DeltaParquetFileFormat
import com.databricks.sql.transaction.tahoe.commands.{OptimizeTableCommand,
  OptimizeTableCommandEdge, WriteIntoDeltaCommand, WriteIntoDeltaEdge}
import com.databricks.sql.transaction.tahoe.coordinatedcommits.{
  CatalogOwnedTableUtils,
  CoordinatedCommitsUtils
}
import com.databricks.sql.transaction.tahoe.rapids.{
  GpuCheckOverflowInTableWrite,
  GpuDeltaLog,
  GpuDeltaV1Write,
  GpuLiquidOptimizeWriteContext,
  GpuLiquidOptimizeWriteIntoDeltaCommandMeta,
  GpuWriteIntoDelta,
  GpuWriteIntoDeltaCommandMeta
}
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.delta.DeltaReadSupport.isDeletionVectorSkipRowColumn
import com.nvidia.spark.rapids.delta.shims.DeltaLogShim
import com.nvidia.spark.rapids.shims.ShimPredicateHelper

import org.apache.spark.sql.{DataFrame, SaveMode, SparkSession}
import org.apache.spark.sql.catalyst.expressions.{
  And,
  AttributeReference,
  EqualTo,
  Expression,
  If,
  IsNotNull,
  Literal,
  Not
}
import org.apache.spark.sql.catalyst.plans.logical.TableSpec
import org.apache.spark.sql.connector.metric.{CustomMetric, CustomTaskMetric}
import org.apache.spark.sql.connector.write.V1Write
import org.apache.spark.sql.execution.{
  ColumnarToRowExec,
  FileSourceScanExec,
  FilterExec,
  ProjectExec,
  RowToColumnarExec,
  SparkPlan
}
import org.apache.spark.sql.execution.command.{DataWritingCommand, RunnableCommand}
import org.apache.spark.sql.execution.datasources.{FileFormat, HadoopFsRelation, LogicalRelation}
import org.apache.spark.sql.execution.datasources.v2.{
  AtomicCreateTableAsSelectExec,
  AtomicReplaceTableAsSelectExec
}
import org.apache.spark.sql.execution.datasources.v2.rapids.{
  GpuAtomicCreateTableAsSelectExec,
  GpuAtomicDeltaWriteContext,
  GpuAtomicReplaceTableAsSelectExec
}
import org.apache.spark.sql.execution.metric.SQLMetric
import org.apache.spark.sql.rapids.{GpuAnd, GpuEqualTo, GpuFileSourceScanExec, GpuNot}
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims
import org.apache.spark.sql.sources.InsertableRelation
import org.apache.spark.sql.types.{StructField, StructType}

abstract class DatabricksDeltaProvider173183Base extends DatabricksDeltaProviderBase {
  private def createGpuWriteIntoDeltaCommandMeta(
    a: WriteIntoDeltaCommand,
    conf: com.nvidia.spark.rapids.RapidsConf,
    p: Option[com.nvidia.spark.rapids.RapidsMeta[_, _, _]],
    r: com.nvidia.spark.rapids.DataFromReplacementRule) =
    if (GpuLiquidOptimizeWriteContext.isActive) {
      new GpuLiquidOptimizeWriteIntoDeltaCommandMeta(a, conf, p, r)
    } else {
      new GpuWriteIntoDeltaCommandMeta(a, conf, p, r)
    }

  private def createOptimizeTableCommandMeta(
    a: OptimizeTableCommand,
    conf: com.nvidia.spark.rapids.RapidsConf,
    p: Option[com.nvidia.spark.rapids.RapidsMeta[_, _, _]],
    r: com.nvidia.spark.rapids.DataFromReplacementRule) =
    new OptimizeTableCommandMeta(a, conf, p, r)

  private def createOptimizeTableCommandEdgeMeta(
    a: OptimizeTableCommandEdge,
    conf: com.nvidia.spark.rapids.RapidsConf,
    p: Option[com.nvidia.spark.rapids.RapidsMeta[_, _, _]],
    r: com.nvidia.spark.rapids.DataFromReplacementRule) =
    new OptimizeTableCommandEdgeMeta(a, conf, p, r)


  override protected def isNativeStagedDeltaWriteActive: Boolean =
    GpuAtomicDeltaWriteContext.isActive

  override def getDataWritingCommandRules: Map[Class[_ <: DataWritingCommand],
      DataWritingCommandRule[_ <: DataWritingCommand]] = {
    Seq(
      GpuOverrides.dataWriteCmd[WriteIntoDeltaCommand](
        "Write files for a DBR Delta transaction",
        createGpuWriteIntoDeltaCommandMeta)
    ).map(r => (r.getClassFor.asSubclass(classOf[DataWritingCommand]), r)).toMap
  }

  override def getExprs: Map[Class[_ <: Expression], ExprRule[_ <: Expression]] = {
    val rules: Seq[ExprRule[_ <: Expression]] = Seq(
      GpuCheckOverflowInTableWrite.exprRule,
      GpuChecksumExpression.exprRule,
      GpuIncrementMetric.exprRule,
      GpuConditionalIncrementMetric.exprRule,
      GpuGenerateIdentityValuesRule.exprRule)
    super.getExprs ++ rules.map(r => (r.getClassFor.asSubclass(classOf[Expression]), r))
  }

  override def getRunnableCommandRules: Map[Class[_ <: RunnableCommand],
      RunnableCommandRule[_ <: RunnableCommand]] = {
    super.getRunnableCommandRules ++ Seq(
      GpuOverrides.runnableCmd[OptimizeTableCommand](
        "Optimize a Delta Lake table",
        createOptimizeTableCommandMeta)
          .disabledByDefault("Delta Lake optimize support is experimental"),
      GpuOverrides.runnableCmd[OptimizeTableCommandEdge](
        "Optimize a Delta Lake table",
        createOptimizeTableCommandEdgeMeta)
          .disabledByDefault("Delta Lake optimize support is experimental")
    ).map(r => (r.getClassFor.asSubclass(classOf[RunnableCommand]), r)).toMap
  }

  override def isSupportedFormat(format: Class[_ <: FileFormat]): Boolean =
    super.isSupportedFormat(format) ||
      format == classOf[GpuDeltaParquetFileFormat] ||
      format == classOf[GpuDeltaParquetFileFormatNativeDV]

  /**
   * DBR 17.3 and 18.3 low shuffle MERGE unmodified-row rewrites require temporary-DV filtering:
   * {{{
   * Reader | Mode          | Temp DVs | Row-index output
   * legacy | PERFILE       | no       | yes, whole-file
   * legacy | MULTITHREADED | no       | no
   * legacy | COALESCING    | no       | no
   * native | PERFILE       | yes      | no
   * native | MULTITHREADED | yes      | yes, file-relative
   * native | COALESCING    | yes      | no
   * }}}
   * Row-index output means the discovery column, distinct from indexes used to apply DVs.
   * DV pushdown requires both predicatePushdown.enabled and useMetadataRowIndex to be true.
   * With either setting disabled, shouldFallback selects classic GPU MERGE for every mode
   * before reader selection. Ordinary reads retain their DV-setting-controlled reader selection.
   *
   * Native DV discovery row-index output is currently implemented only for MULTITHREADED.
   * For discovery, the native reader maps configured COALESCING (including AUTO when coalescing
   * is eligible) to MULTITHREADED so it can produce file-relative row indexes. PERFILE discovery
   * uses the legacy row-index path. Rewrites follow normal reader-mode eligibility rules.
   * The unmodified-row rewrite marker enables the native-DV prerequisite check below; the
   * changed-row retention marker also switches the native reader to keep-marked-rows mode.
   * TODO: Native PERFILE/COALESCING discovery row indexes: NVIDIA/cudf-spark#16323.
   */
  override def getReadFileFormat(
      relation: HadoopFsRelation, rapidsConf: RapidsConf): FileFormat = {
    val fmt = relation.fileFormat.asInstanceOf[DeltaParquetFileFormat]
    val isLowShuffleMergeDiscoveryScan =
      GpuDeltaParquetFileFormat.isLowShuffleMergeDiscoveryScan(relation.options)
    val isLowShuffleMergeRewriteScan =
      GpuDeltaParquetFileFormat.isLowShuffleMergeRewriteScan(relation.options) ||
        GpuDeltaParquetFileFormat.isLowShuffleMergeRetentionScan(relation.options)
    val useNativeReader = if (!isLowShuffleMergeDiscoveryScan && !isLowShuffleMergeRewriteScan) {
      isPushDVPredicateDownEnabled(rapidsConf)
    } else {
      require(isPushDVPredicateDownEnabled(rapidsConf),
        "Low shuffle MERGE scans with disabled native DV processing must fall back " +
          "to classic GPU MERGE before reader selection")
      if (isLowShuffleMergeDiscoveryScan) {
        !rapidsConf.isParquetPerFileReadEnabled
      } else {
        true
      }
    }
    if (useNativeReader) {
      GpuDeltaParquetFileFormatNativeDV(
        relation = relation,
        protocol = fmt.protocol,
        metadata = fmt.metadata,
        generateRowIndexFilterId = fmt.generateRowIndexFilterId,
        generateRowIndexFilterColumn = fmt.generateRowIndexFilterColumn,
        nullableRowTrackingConstantFields = fmt.nullableRowTrackingConstantFields,
        nullableRowTrackingGeneratedFields = fmt.nullableRowTrackingGeneratedFields,
        optimizationsEnabled = fmt.optimizationsEnabled,
        tablePath = fmt.tablePath,
        isCDCRead = fmt.isCDCRead)
    } else {
      GpuDeltaParquetFileFormat.convertToGpu(relation)
    }
  }

  override def isPushDVPredicateDownEnabled(conf: RapidsConf): Boolean =
    DeltaReadSupport.isPushDVPredicateDownEnabled(conf)

  override def tryPushDVPredicateDownToScan(plan: SparkPlan): SparkPlan = {
    val pushed = DatabricksDVPredicatePushdown.pushToScan(plan)
    DatabricksDVPredicatePushdown.mergeIdenticalProjects(pushed)
  }

  override def pruneFileMetadata(plan: SparkPlan): SparkPlan = {
    def pruneMetadataProject(
        project: GpuProjectExec,
        scan: GpuFileSourceScanExec): SparkPlan = {
      // A table may have a real column with the same name as DBR's temporary row index.
      val hasUserRowIndexColumn = scan.relation.fileFormat match {
        case format: GpuDeltaParquetFileFormatBase =>
          val resolver = scan.relation.sparkSession.sessionState.conf.resolver
          format.referenceSchema.fieldNames.exists(
            resolver(_, DeltaParquetFileFormat.ROW_INDEX_STRUCT_FIELD.name))
        case _ => false
      }
      def isUnusedRowIndex(field: StructField): Boolean =
        !hasUserRowIndexColumn &&
          field.name == DeltaParquetFileFormat.ROW_INDEX_STRUCT_FIELD.name &&
          !GpuDeltaParquetFileFormatBase.isGpuRowIndexColumn(field)

      project.withProjectList(project.projectList.filterNot(_.name == "_metadata"))
        .withNewChildren(Seq(
          scan.copy(
            originalOutput = scan.originalOutput.filterNot { attr =>
              isUnusedRowIndex(StructField(
                attr.name, attr.dataType, attr.nullable, attr.metadata))
            },
            requiredSchema = StructType(
              scan.requiredSchema.filterNot(isUnusedRowIndex)
            ))(scan.rapidsConf, scan.partitionPlanningScan)))
    }

    plan match {
      case dvRoot @ GpuProjectExec(outputList,
      dvFilter @ GpuFilterExec(condition,
      dvFilterInput @ GpuProjectExec(inputList, fsse: GpuFileSourceScanExec, _)), _)
          if condition.references.exists(ref => isDeletionVectorSkipRowColumn(ref.name)) &&
          !outputList.flatMap(_.references).exists(_.name == "_metadata") &&
          inputList.exists(_.name == "_metadata") =>
        dvRoot.withNewChildren(Seq(
          dvFilter.withNewChildren(Seq(
            pruneMetadataProject(dvFilterInput, fsse)))))
      // Defensive match for a CPU FilterExec shape before GPU/CPU transitions are inserted.
      case dvRoot @ GpuProjectExec(outputList,
      dvFilter @ FilterExec(condition,
      dvFilterInput @ GpuProjectExec(inputList, fsse: GpuFileSourceScanExec, _)), _)
          if condition.references.exists(ref => isDeletionVectorSkipRowColumn(ref.name)) &&
          !outputList.flatMap(_.references).exists(_.name == "_metadata") &&
          inputList.exists(_.name == "_metadata") =>
        dvRoot.withNewChildren(Seq(
          dvFilter.withNewChildren(Seq(
            pruneMetadataProject(dvFilterInput, fsse)))))
      case dvRoot @ GpuProjectExec(outputList,
      rowToCol @ RowToColumnarExec(
      dvFilter @ FilterExec(condition,
      colToRow @ ColumnarToRowExec(
      dvFilterInput @ GpuProjectExec(inputList, fsse: GpuFileSourceScanExec, _)))), _)
          if condition.references.exists(ref => isDeletionVectorSkipRowColumn(ref.name)) &&
          !outputList.flatMap(_.references).exists(_.name == "_metadata") &&
          inputList.exists(_.name == "_metadata") =>
        dvRoot.withNewChildren(Seq(
          rowToCol.withNewChildren(Seq(
            dvFilter.withNewChildren(Seq(
              colToRow.withNewChildren(Seq(
                pruneMetadataProject(dvFilterInput, fsse)))))))))
      case _ =>
        plan.withNewChildren(plan.children.map(pruneFileMetadata))
    }
  }

  override def isDVScan(meta: SparkPlanMeta[FileSourceScanExec]): Boolean =
    DeltaReadSupport.isDVScan(meta)

  def isDmlMetricDVScan(meta: SparkPlanMeta[FileSourceScanExec]): Boolean =
    DeltaReadSupport.isDmlMetricDVScan(meta)

  override protected def toGpuWrite(
     writeConfig: DeltaWriteV1Config,
     rapidsConf: RapidsConf): V1Write = new GpuDeltaV1Write {
    // Report the replaced DBR write's metrics so the V1 fallback exec returns the same
    // (num_affected_rows, num_inserted_rows) row.
    @volatile private var commitSqlMetrics: Map[String, SQLMetric] = Map.empty

    override def supportedCustomMetrics(): Array[CustomMetric] =
      writeConfig.cpuWriteMetrics.toArray

    override def reportDriverMetrics(): Array[CustomTaskMetric] =
      commitSqlMetrics.map { case (metricName, metric) =>
        val metricValue = metric.value
        new CustomTaskMetric {
          override def name(): String = metricName
          override def value(): Long = metricValue
        }
      }.toArray

    override def toInsertableRelation(): InsertableRelation = {
      new InsertableRelation {
        override def insert(data: DataFrame, overwrite: Boolean): Unit = {
          val session = data.sparkSession
          val deltaLog = writeConfig.deltaLog

          // The V1 write adapter does not carry Databricks transaction metadata options.
          // Seed WriteIntoDeltaEdge from the current snapshot, matching existing DB shims.
          val cpuWrite = WriteIntoDeltaEdge(
            deltaLog,
            if (writeConfig.forceOverwrite) SaveMode.Overwrite else SaveMode.Append,
            new DeltaOptions(writeConfig.options.toMap, session.sessionState.conf),
            Nil,
            DeltaLogShim.getMetadata(deltaLog).configuration,
            data)
          val gpuWrite = GpuWriteIntoDelta(new GpuDeltaLog(deltaLog, rapidsConf), cpuWrite)
          try {
            gpuWrite.run(session)
          } finally {
            commitSqlMetrics = gpuWrite.getCommitSqlMetrics
          }

          // Match InsertInto behavior by refreshing cached plans that refer to this relation,
          // including the relation itself when it is cached.
          val classic = TrampolineConnectShims.getActiveSession
          classic.sharedState.cacheManager.recacheByPlan(
            classic, LogicalRelation(deltaLog.createRelation()))
        }
      }
    }
  }

  override def tagForGpu(
      cpuExec: AtomicCreateTableAsSelectExec,
      meta: AtomicCreateTableAsSelectExecMeta): Unit = {
    tagUnsupportedTableSpec(meta, cpuExec.tableSpec, cpuExec.session)
    super.tagForGpu(cpuExec, meta)
  }

  override def convertToGpu(
      cpuExec: AtomicCreateTableAsSelectExec,
      meta: AtomicCreateTableAsSelectExecMeta): GpuExec = {
    GpuAtomicCreateTableAsSelectExec(
      cpuExec.output,
      cpuExec.catalog,
      cpuExec.ident,
      cpuExec.partitioning,
      cpuExec.query,
      cpuExec.tableSpec,
      cpuExec.writeOptions,
      cpuExec.ifNotExists)
  }

  override def tagForGpu(
      cpuExec: AtomicReplaceTableAsSelectExec,
      meta: AtomicReplaceTableAsSelectExecMeta): Unit = {
    tagUnsupportedTableSpec(meta, cpuExec.tableSpec, cpuExec.session)
    super.tagForGpu(cpuExec, meta)
  }

  override def convertToGpu(
      cpuExec: AtomicReplaceTableAsSelectExec,
      meta: AtomicReplaceTableAsSelectExecMeta): GpuExec = {
    GpuAtomicReplaceTableAsSelectExec(
      cpuExec.output,
      cpuExec.catalog,
      cpuExec.ident,
      cpuExec.partitioning,
      cpuExec.query,
      cpuExec.tableSpec,
      cpuExec.writeOptions,
      cpuExec.orCreate,
      cpuExec.invalidateCache)
  }

  // The atomic wrappers retain DBR's native catalog and staged table, but these table-creation
  // features remain fail-closed until their native metadata and catalog paths have dedicated
  // correctness coverage:
  //   - row filter / column mask             -> https://github.com/NVIDIA/spark-rapids/issues/14601
  //   - catalog-owned / coordinated commits  -> https://github.com/NVIDIA/spark-rapids/issues/14601
  //   - liquid clustering / auto TTL         -> https://github.com/NVIDIA/spark-rapids/issues/14599
  private def tagUnsupportedTableSpec(
      meta: RapidsMeta[_, _, _],
      tableSpec: TableSpec,
      spark: SparkSession): Unit = {
    if (tableSpec.rowFilter.isDefined) {
      meta.willNotWorkOnGpu("Delta CTAS/RTAS with a row filter is not supported on GPU")
    }
    if (tableSpec.columnMasks.isDefined) {
      meta.willNotWorkOnGpu("Delta CTAS/RTAS with column masks is not supported on GPU")
    }
    if (tableSpec.clusterSpec.isDefined) {
      meta.willNotWorkOnGpu("Delta CTAS/RTAS with liquid clustering is not supported on GPU")
    }
    if (tableSpec.autoTTLSpec.isDefined) {
      meta.willNotWorkOnGpu("Delta CTAS/RTAS with auto-TTL is not supported on GPU")
    }
    val hasCatalogOwnedConfig =
      CatalogOwnedTableUtils.shouldEnableCatalogOwned(spark, tableSpec.properties, false)
    val hasDefaultCatalogOwnedConfig = CatalogOwnedTableUtils.defaultCatalogOwnedEnabled(spark)
    if (hasCatalogOwnedConfig || hasDefaultCatalogOwnedConfig) {
      meta.willNotWorkOnGpu(
        "Delta CTAS/RTAS for a catalog-owned table is not supported on GPU")
    }
    val ccKeys = CoordinatedCommitsUtils.TABLE_PROPERTY_KEYS.toSet
    val hasExplicitCCConfig =
      tableSpec.properties.keysIterator.exists(key => containsKeyIgnoreCase(ccKeys, key))
    val hasDefaultCCConfig =
      CoordinatedCommitsUtils.getDefaultCCConfigurations(spark, true).nonEmpty
    if (hasExplicitCCConfig || hasDefaultCCConfig) {
      meta.willNotWorkOnGpu(
        "Delta CTAS/RTAS configuring coordinated commits is not supported on GPU")
    }
    // DBR 17.3 and 18.3 can enable deletion vectors during table creation from either an explicit
    // table property or the session default-property conf. The CPU CreateDeltaTableCommand updates
    // metadata for that case; the GPU command does not yet, so keep the plan on CPU rather than
    // creating a table with DV unexpectedly disabled. Heuristic auto-enable cases are covered by
    // the broader create-command port tracked in
    // https://github.com/NVIDIA/spark-rapids/issues/14601.
    val dvConf = DeltaConfigs.ENABLE_DELETION_VECTORS_CREATION
    val dvKeys = (dvConf.key +: dvConf.alternateKeys).toSet
    val dvExplicitlyEnabled = tableSpec.properties.collectFirst {
      case (key, value) if containsKeyIgnoreCase(dvKeys, key) => value
    }.exists(trueOrInvalidBoolean)
    val dvEnabledByDefaultConf =
      spark.conf.getOption(dvConf.defaultTablePropertyKey).exists(trueOrInvalidBoolean)
    if (dvExplicitlyEnabled || dvEnabledByDefaultConf) {
      meta.willNotWorkOnGpu(
        "Delta CTAS/RTAS that creates a table with Deletion Vectors enabled is not " +
          "supported on GPU")
    }
  }

  private def containsKeyIgnoreCase(keys: Set[String], key: String): Boolean =
    keys.exists(_.equalsIgnoreCase(key))

  private def trueOrInvalidBoolean(value: String): Boolean =
    !value.trim.equalsIgnoreCase("false")
}

private object DatabricksDVPredicatePushdown extends ShimPredicateHelper {

  def pushToScan(plan: SparkPlan): SparkPlan = {
    def isDeletionVectorSkipRowColumnEqualToFalse(left: Expression, right: Expression): Boolean = {
      isDeletionVectorSkipRowColumnRef(left) && isZeroOrFalseLiteral(right) ||
        isDeletionVectorSkipRowColumnRef(right) && isZeroOrFalseLiteral(left)
    }

    def isDVCondition(condition: Expression): Boolean = {
      condition match {
        case GpuEqualTo(left, right) =>
          isDeletionVectorSkipRowColumnEqualToFalse(left, right)
        case EqualTo(left, right) =>
          isDeletionVectorSkipRowColumnEqualToFalse(left, right)
        case GpuNot(child) =>
          isDeletionVectorSkipRowColumnRef(child)
        case Not(child) =>
          isDeletionVectorSkipRowColumnRef(child)
        case GpuIsNotNull(child) =>
          isDeletionVectorSkipRowColumnRef(child)
        case IsNotNull(child) =>
          isDeletionVectorSkipRowColumnRef(child)
        case GpuIf(predicateExpr, trueExpr, falseExpr) =>
          isDVCondition(predicateExpr) &&
            isDVCondition(trueExpr) &&
            !falseExpr.references.exists(ref => isDeletionVectorSkipRowColumn(ref.name))
        case If(predicateExpr, trueExpr, falseExpr) =>
          isDVCondition(predicateExpr) &&
            isDVCondition(trueExpr) &&
            !falseExpr.references.exists(ref => isDeletionVectorSkipRowColumn(ref.name))
        case _ => false
      }
    }

    def isDeletionVectorSkipRowColumnRef(expr: Expression): Boolean = {
      expr match {
        case attr: AttributeReference if isDeletionVectorSkipRowColumn(attr.name) => true
        case _ => false
      }
    }

    def isZeroOrFalseLiteral(expr: Expression): Boolean = {
      expr match {
        case GpuLiteral(value: Number, _) if value.longValue() == 0L => true
        case GpuLiteral(value: Boolean, _) if !value => true
        case Literal(value: Number, _) if value.longValue() == 0L => true
        case Literal(value: Boolean, _) if !value => true
        case _ => false
      }
    }

    def pruneDeletionVectorSkipRowColumn(plan: SparkPlan): SparkPlan = {
      plan.transformUp {
        case project @ ProjectExec(projectList, _) =>
          project.copy(projectList = projectList.filterNot(isDeletionVectorSkipRowColumnRef))
        case project @ GpuProjectExec(projectList, _, _) =>
          project.withProjectList(projectList.filterNot(isDeletionVectorSkipRowColumnRef))
        case fsse: FileSourceScanExec =>
          fsse.copy(
            output = fsse.output.filterNot(attr => isDeletionVectorSkipRowColumn(attr.name)),
            requiredSchema = StructType(fsse.requiredSchema.filterNot(field =>
              isDeletionVectorSkipRowColumn(field.name))),
            // AQE expects expressions in dataFilters to exist in the output of the scan.
            // It will not reuse the stage of the scan otherwise. Since we are removing
            // the deletion-vector skip-row column from scan's output, remove the
            // corresponding filter from dataFilters as well.
            dataFilters = fsse.dataFilters.filterNot(isDVCondition))
        case fsse: GpuFileSourceScanExec =>
          fsse.copy(
            originalOutput = fsse.originalOutput.filterNot(attr =>
              isDeletionVectorSkipRowColumn(attr.name)),
            requiredSchema = StructType(fsse.requiredSchema.filterNot(field =>
              isDeletionVectorSkipRowColumn(field.name))),
            // AQE expects expressions in dataFilters to exist in the output of the scan.
            // It will not reuse the stage of the scan otherwise. Since we are removing
            // the deletion-vector skip-row column from scan's output, remove the
            // corresponding filter from dataFilters as well.
            dataFilters = fsse.dataFilters.filterNot(isDVCondition(_)))(
            fsse.rapidsConf, fsse.partitionPlanningScan)
      }
    }

    def hasNativeDeletionVectorGpuScan(plan: SparkPlan): Boolean = {
      // Only native GPU DV scans can replace the skip-row filter. DB DML bitmap-writing
      // plans may still need that filter even when the plugin is enabled.
      plan.exists {
        case fsse: FileSourceScanExec =>
          fsse.relation.fileFormat.isInstanceOf[GpuDeltaParquetFileFormatNativeDV]
        case fsse: GpuFileSourceScanExec =>
          fsse.relation.fileFormat.isInstanceOf[GpuDeltaParquetFileFormatNativeDV]
        case _ => false
      }
    }

    def rewriteFilter(
        condition: Expression,
        child: SparkPlan,
        combinePredicates: (Expression, Expression) => Expression,
        copyFilter: (Expression, SparkPlan) => SparkPlan): Option[SparkPlan] = {
      val conjuncts = splitConjunctivePredicates(condition)
      val (dvPredicates, otherPredicates) = conjuncts.partition { predicate =>
        predicate.references.size == 1 &&
          predicate.references.exists(ref => isDeletionVectorSkipRowColumn(ref.name)) &&
          isDVCondition(predicate)
      }
      val otherPredicatesReadingSkipRow = otherPredicates.exists { predicate =>
        predicate.references.exists(ref => isDeletionVectorSkipRowColumn(ref.name))
      }
      if (dvPredicates.nonEmpty &&
          !otherPredicatesReadingSkipRow &&
          hasNativeDeletionVectorGpuScan(child)) {
        val newChild = pruneDeletionVectorSkipRowColumn(child)
        Some(if (otherPredicates.isEmpty) {
          newChild
        } else {
          copyFilter(otherPredicates.reduce(combinePredicates), newChild)
        })
      } else {
        None
      }
    }

    plan.transformUp {
      case filter @ GpuFilterExec(condition, child)
          if condition.references.exists(ref => isDeletionVectorSkipRowColumn(ref.name)) =>
        rewriteFilter(condition, child, GpuAnd(_, _),
          (newCondition, newChild) => filter.copy(condition = newCondition,
            child = newChild)(filter.coalesceAfter)).getOrElse(filter)
      case filter @ FilterExec(condition, child)
          if condition.references.exists(ref => isDeletionVectorSkipRowColumn(ref.name)) =>
        rewriteFilter(condition, child, And(_, _),
          (newCondition, newChild) => filter.copy(condition = newCondition, child = newChild))
          .getOrElse(filter)
    }
  }

  def mergeIdenticalProjects(plan: SparkPlan): SparkPlan = {
    plan.transformUp {
      case p @ GpuProjectExec(projList1,
      GpuProjectExec(projList2, child, enablePreSplit1), enablePreSplit2) =>
        val projSet1 = projList1.map(_.exprId).toSet
        val projSet2 = projList2.map(_.exprId).toSet
        // An Alias carries the exprId it defines, so equal exprId sets do not imply
        // identical projections: merging over an alias-computing child would drop the
        // alias's only producer ("Couldn't find <attr>"). Merge only pure pass-throughs.
        if (projSet1 == projSet2 && projList2.forall(_.isInstanceOf[AttributeReference])) {
          p.withProjectList(projList1, newChild = child,
            preSplit = enablePreSplit1 && enablePreSplit2)
        } else {
          p
        }
    }
  }
}
