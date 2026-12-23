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
package com.nvidia.spark.rapids.shims

import com.nvidia.spark.rapids._

import org.apache.spark.sql.{SparkSession => SqlSparkSession}
import org.apache.spark.sql.catalyst.TableIdentifier
import org.apache.spark.sql.catalyst.catalog.{CatalogTable, CatalogTablePartition}
import org.apache.spark.sql.catalyst.catalog.CatalogTypes.TablePartitionSpec
import org.apache.spark.sql.catalyst.expressions.{Expression, KnownNotContainsNull}
import org.apache.spark.sql.catalyst.expressions.objects.Invoke
import org.apache.spark.sql.catalyst.expressions.variant.VariantGet
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.TableCacheQueryStageExec
import org.apache.spark.sql.execution.datasources.{FilePartition, PartitionedFile}
import org.apache.spark.sql.rapids.shims.InvokeExprMeta

trait Spark400PlusDBShims extends Spark341PlusDBShims {

  private class KnownNotContainsNullMetaImpl(
      a: KnownNotContainsNull,
      conf: com.nvidia.spark.rapids.RapidsConf,
      p: Option[com.nvidia.spark.rapids.RapidsMeta[_, _, _]],
      r: com.nvidia.spark.rapids.DataFromReplacementRule)
      extends UnaryExprMeta[KnownNotContainsNull](a, conf, p, r) {
          override def convertToGpu(child: Expression): GpuExpression =
            GpuKnownNotContainsNull(child)
        }

  private def createKnownNotContainsNullMeta(
      a: KnownNotContainsNull,
      conf: com.nvidia.spark.rapids.RapidsConf,
      p: Option[com.nvidia.spark.rapids.RapidsMeta[_, _, _]],
      r: com.nvidia.spark.rapids.DataFromReplacementRule) =
    new KnownNotContainsNullMetaImpl(a, conf, p, r)
  override def getExprs: Map[Class[_ <: Expression], ExprRule[_ <: Expression]] = {
    val shimExprs: Map[Class[_ <: Expression], ExprRule[_ <: Expression]] = Seq(
      GpuOverrides.expr[KnownNotContainsNull](
        "Tags an array expression as known to not contain null elements (e.g. from array_compact).",
        ExprChecks.unaryProjectInputMatchesOutput(
          TypeSig.ARRAY.nested(TypeSig.commonCudfTypes + TypeSig.DECIMAL_128 + TypeSig.NULL +
            TypeSig.BINARY + TypeSig.ARRAY + TypeSig.STRUCT + TypeSig.MAP),
          TypeSig.ARRAY.nested(TypeSig.all)),
        createKnownNotContainsNullMeta),
      GpuOverrides.expr[Invoke](
        "Calls the specified function on an object. This is a wrapper to other expressions, so " +
          "can not know the details in advance. E.g.: between is replaced by " +
          "And(GreaterThanOrEqual(ref, lower), LessThanOrEqual(ref, upper);  StructToJson is " +
          "replaced by Invoke(Literal(StructsToJsonEvaluator), evaluate, string_type, arguments)",
        InvokeCheck,
        InvokeExprMeta)
        .note("The supported types are not deterministic since it's a dynamic expression"),
      GpuOverrides.expr[VariantGet](
        "Extracts a field from a Variant value by path",
        ExprChecks.binaryProject(
          (TypeSig.integral + TypeSig.fp + TypeSig.BOOLEAN + TypeSig.STRING +
            TypeSig.TIMESTAMP + TypeSig.DECIMAL_128)
            .withPsNote(TypeEnum.DECIMAL, "Only nonnegative scales are supported"),
          TypeSig.integral + TypeSig.fp + TypeSig.BOOLEAN + TypeSig.STRING + TypeSig.TIMESTAMP +
            TypeSig.DECIMAL_128,
          ("variant", TypeSig.VARIANT, TypeSig.VARIANT),
          ("path", TypeSig.lit(TypeEnum.STRING), TypeSig.STRING)),
        GpuVariantGetMeta)
        .incompat("Boolean, integer, floating-point, and string targets decode exact physical " +
          "types and may differ from Spark casts, and timestamp targets may differ from Spark " +
          "for strings in the earliest second Spark holds or with a DEL character before the " +
          "time zone. For targets other than decimal, " +
          "object field ids that are unsorted or outside the metadata dictionary, which the " +
          "Variant spec forbids, can return NULL where Spark returns a value or raises an error")
    ).map(r => (r.getClassFor.asSubclass(classOf[Expression]), r)).toMap
    super.getExprs ++ shimExprs
  }

  override def listPartitionsByFilter(
      sparkSession: SqlSparkSession,
      tableName: TableIdentifier,
      predicates: Seq[Expression],
      resolvedCatalogTable: Option[CatalogTable]): Seq[CatalogTablePartition] = {
    sparkSession.sessionState.catalog.listPartitionsByFilter(
      tableName, predicates, resolvedCatalogTable)
  }

  override def listPartitions(
      sparkSession: SqlSparkSession,
      tableName: TableIdentifier,
      partialSpec: Option[TablePartitionSpec],
      resolvedCatalogTable: Option[CatalogTable]): Seq[CatalogTablePartition] = {
    sparkSession.sessionState.catalog.listPartitions(
      tableName, partialSpec, resolvedCatalogTable = resolvedCatalogTable)
  }

  override def getPartitionFiles(partition: FilePartition): Seq[PartitionedFile] = {
    partition.filesWithAbsolutePaths.toSeq
  }

  override def getTableCacheNonQueryStagePlan(plan: SparkPlan): Option[SparkPlan] = {
    plan match {
      case tcqs: TableCacheQueryStageExec => Some(tcqs.plan)
      case _ => None
    }
  }
}
