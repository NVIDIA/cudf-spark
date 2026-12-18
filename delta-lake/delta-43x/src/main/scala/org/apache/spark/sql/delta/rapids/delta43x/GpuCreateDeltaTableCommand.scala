/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * This file was derived from CreateDeltaTableCommand.scala in the
 * Delta Lake project at https://github.com/delta-io/delta.
 *
 * Copyright (2021) The Delta Lake Project Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.apache.spark.sql.delta.rapids.delta43x

import com.nvidia.spark.rapids.RapidsConf
import org.apache.hadoop.fs.Path

import org.apache.spark.sql.{SaveMode, SparkSession}
import org.apache.spark.sql.catalyst.catalog.{CatalogStorageFormat, CatalogTable}
import org.apache.spark.sql.catalyst.expressions.Attribute
import org.apache.spark.sql.catalyst.plans.logical.LogicalPlan
import org.apache.spark.sql.catalyst.util.CharVarcharUtils
import org.apache.spark.sql.delta.{CatalogOwnedTableFeature, DeltaErrors, DeltaOptions, Snapshot, UniversalFormat}
import org.apache.spark.sql.delta.actions.{Metadata, Protocol, TableFeatureProtocolUtils}
import org.apache.spark.sql.delta.commands.TableCreationModes
import org.apache.spark.sql.delta.coordinatedcommits.CatalogOwnedTableUtils
import org.apache.spark.sql.delta.hooks.{UpdateCatalog, UpdateCatalogFactory}
import org.apache.spark.sql.delta.rapids.{GpuCreateDeltaTableCommand40x42xBase, GpuDeltaLog, GpuOptimisticTransactionBase}
import org.apache.spark.sql.delta.util.{Utils => DeltaUtils}

case class GpuCreateDeltaTableCommand(
    table: CatalogTable,
    existingTableOpt: Option[CatalogTable],
    mode: SaveMode,
    query: Option[LogicalPlan],
    operation: TableCreationModes.CreationMode = TableCreationModes.Create,
    tableByPath: Boolean = false,
    override val output: Seq[Attribute] = Nil,
    protocol: Option[Protocol] = None,
    allowCatalogManaged: Boolean = false,
    createTableFunc: Option[(CatalogTable, Snapshot) => Unit] = None)(
    @transient rapidsConf: RapidsConf)
  extends GpuCreateDeltaTableCommand40x42xBase(
    table, existingTableOpt, mode, query, operation, tableByPath, output, protocol,
    createTableFunc, rapidsConf) {

  override protected def isInsertAtomicReplaceOp(options: DeltaOptions): Boolean =
    options.isInsertAtomicReplaceOp

  override protected def validateOptionsForMetadataReplacement(options: DeltaOptions): Unit = {
    if (options.isReplaceOnOrUsingDefined) {
      throw DeltaErrors.dfv2CreateReplaceIncompatibleReplaceOnOrUsingError()
    }
  }

  override protected def enforceDependenciesInConfiguration(
      sparkSession: SparkSession,
      configuration: Map[String, String],
      snapshot: Snapshot): Map[String, String] = {
    enforceDependenciesInConfiguration(sparkSession, table, configuration, snapshot)
  }

  override protected def enforceDependenciesInConfiguration(
      sparkSession: SparkSession,
      tableDesc: CatalogTable,
      configuration: Map[String, String],
      snapshot: Snapshot): Map[String, String] = {
    UniversalFormat.enforceDependenciesInConfiguration(
      sparkSession, tableDesc, configuration, snapshot)
  }

  override protected def validateCatalogManagedTable(sparkSession: SparkSession): Unit = {
    val tableFeatures =
      TableFeatureProtocolUtils.getSupportedFeaturesFromTableConfigs(table.properties)
    if (!allowCatalogManaged &&
        (tableFeatures.contains(CatalogOwnedTableFeature) ||
          CatalogOwnedTableUtils.defaultCatalogOwnedEnabled(sparkSession))) {
      throw DeltaErrors.deltaCannotCreateCatalogManagedTable()
    }
  }

  override protected def validateCatalogManagedTableProperties(
      sparkSession: SparkSession,
      gpuDeltaLog: GpuDeltaLog,
      tableWithLocation: CatalogTable): Unit = {
    val deltaLog = gpuDeltaLog.deltaLog
    CatalogOwnedTableUtils.validatePropertiesForCreateDeltaTableCommand(
      spark = sparkSession,
      tableExists = deltaLog.tableExists,
      query = query,
      catalogTableProperties = tableWithLocation.properties,
      catalogTable = tableWithLocation,
      existingTableSnapshotOpt =
        if (deltaLog.tableExists) Some(deltaLog.unsafeVolatileSnapshot) else None)
  }

  override protected def metadataForReplace(
      txn: GpuOptimisticTransactionBase,
      metadata: Metadata): Metadata = {
    if (allowCatalogManaged && txn.snapshot.isCatalogOwned) {
      metadata.copy(id = txn.snapshot.metadata.id)
    } else {
      metadata
    }
  }

  override protected def catalogTableForTransaction: Option[CatalogTable] = existingTableOpt

  override protected def getGpuDeltaLogForTable(
      sparkSession: SparkSession,
      existingTableOpt: Option[CatalogTable],
      tableLocation: Path,
      fileSystemOptions: Map[String, String]): GpuDeltaLog = {
    new GpuDeltaLog(
      DeltaUtils.getDeltaLogFromTableOrPath(
        sparkSession, existingTableOpt, tableLocation, fileSystemOptions),
      rapidsConf)
  }

  override protected def createCatalogTableForCreateOrReplace(
      sparkSession: SparkSession,
      table: CatalogTable,
      snapshot: Snapshot,
      createTableFunc: Option[(CatalogTable, Snapshot) => Unit]): Unit = {
    createTableFunc match {
      case Some(createFunc) => createFunc(table, snapshot)
      case None => super.createCatalogTableForCreateOrReplace(
        sparkSession, table, snapshot, createTableFunc)
    }
  }

  // Catalog-managed tables are owned by the delegated V2 catalog plugin (for example Unity
  // Catalog), so the session catalog's post-commit UpdateCatalogHook must not run.
  override protected def updateExistingCatalogTable(
      sparkSession: SparkSession,
      table: CatalogTable,
      snapshot: Snapshot): Unit = {
    if (!allowCatalogManaged) {
      UpdateCatalogFactory.getUpdateCatalogHook(table, sparkSession)
        .updateSchema(sparkSession, snapshot)
    }
  }

  override protected def cleanupTableDefinitionWhenCatalogUpdateDisabled(
      table: CatalogTable,
      snapshot: Snapshot,
      storage: CatalogStorageFormat): CatalogTable = {
    if (allowCatalogManaged) {
      // Setting table properties is required for creating catalogManaged tables.
      table.copy(
        schema = CharVarcharUtils.getRawSchema(snapshot.schema),
        partitionColumnNames = snapshot.metadata.partitionColumns,
        properties = UpdateCatalog.updatedProperties(snapshot),
        storage = storage,
        tracksPartitionsInCatalog = true)
    } else {
      super.cleanupTableDefinitionWhenCatalogUpdateDisabled(table, snapshot, storage)
    }
  }
}
