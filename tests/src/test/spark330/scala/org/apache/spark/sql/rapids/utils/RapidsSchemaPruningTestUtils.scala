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
{"spark":["330","340"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.utils

import org.scalactic.Equality
import org.scalatest.Assertions

import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.catalyst.parser.CatalystSqlParser
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanHelper
import org.apache.spark.sql.types.StructType

trait RapidsSchemaPruningTestUtils extends Assertions with AdaptiveSparkPlanHelper {
  protected def schemaEquality: Equality[StructType]

  protected def checkScanSchema(
      df: DataFrame,
      expectedSchemaCatalogStrings: String*)
      (scanSchema: PartialFunction[SparkPlan, StructType]): Unit = {
    val fileSourceScanSchemas =
      collect(df.queryExecution.executedPlan)(scanSchema)
    assert(fileSourceScanSchemas.size === expectedSchemaCatalogStrings.size,
      s"Found ${fileSourceScanSchemas.size} file sources in dataframe, " +
        s"but expected $expectedSchemaCatalogStrings")
    fileSourceScanSchemas.zip(expectedSchemaCatalogStrings).foreach {
      case (actualScanSchema, expectedScanSchemaCatalogString) =>
        val expectedScanSchema = CatalystSqlParser.parseDataType(expectedScanSchemaCatalogString)
        implicit val equality: Equality[StructType] = schemaEquality
        assert(actualScanSchema === expectedScanSchema)
    }
  }
}
