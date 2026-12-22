/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.apache.spark.sql.rapids.suites

import scala.collection.mutable.ArrayBuffer

import org.apache.spark.sql.catalyst.plans.logical.LogicalPlan
import org.apache.spark.sql.connector.FileDataSourceV2FallBackSuite
import org.apache.spark.sql.execution.QueryExecution
import org.apache.spark.sql.execution.datasources.InsertIntoHadoopFsRelationCommand
import org.apache.spark.sql.execution.datasources.parquet.ParquetFileFormat
import org.apache.spark.sql.execution.datasources.v2.parquet.ParquetDataSourceV2
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}
import org.apache.spark.sql.util.QueryExecutionListener

class RapidsFileDataSourceV2FallBackSuite
    extends FileDataSourceV2FallBackSuite with RapidsSQLTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsFileDataSourceV2FallBackSuite

  testRapids("Fallback Parquet V2 to V1") {
    Seq("parquet", classOf[ParquetDataSourceV2].getCanonicalName).foreach { format =>
      withSQLConf(SQLConf.USE_V1_SOURCE_LIST.key -> format) {
        val commands = ArrayBuffer.empty[(String, LogicalPlan)]
        val exceptions = ArrayBuffer.empty[(String, Exception)]
        val listener = new QueryExecutionListener {
          override def onFailure(
              funcName: String,
              qe: QueryExecution,
              exception: Exception): Unit = {
            exceptions += funcName -> exception
          }

          override def onSuccess(funcName: String, qe: QueryExecution, duration: Long): Unit = {
            commands += funcName -> qe.logical
          }
        }
        // Drain commands from earlier tests before registering this listener.
        sparkContext.listenerBus.waitUntilEmpty()
        spark.listenerManager.register(listener)

        try {
          withTempPath { path =>
            val inputData = spark.range(10)
            inputData.write.format(format).save(path.getCanonicalPath)
            sparkContext.listenerBus.waitUntilEmpty()
            assert(
              exceptions.isEmpty,
              s"Unexpected QueryExecutionListener failures: ${exceptions.mkString(", ")}")
            // A previous read's collect callback may still be delivered asynchronously.
            val writeCommands = commands.filter(_._1 == "command")
            assert(writeCommands.length == 1)
            assert(writeCommands.head._2.isInstanceOf[InsertIntoHadoopFsRelationCommand])
            assert(writeCommands.head._2.asInstanceOf[InsertIntoHadoopFsRelationCommand]
              .fileFormat.isInstanceOf[ParquetFileFormat])
            val df = spark.read.format(format).load(path.getCanonicalPath)
            checkAnswer(df, inputData.toDF())
            assert(df.queryExecution.executedPlan.exists(
              _.isInstanceOf[GpuFileSourceScanExec]))
          }
        } finally {
          spark.listenerManager.unregister(listener)
        }
      }
    }
  }
}

object RapidsFileDataSourceV2FallBackSuite
    extends SuiteTestSettings[RapidsFileDataSourceV2FallBackSuite](strictGpuValidation = false) {
  suite
    .exclude("Fallback Parquet V2 to V1",
      ADJUST_UT("Replaced by a testRapids version that preserves V1 fallback assertions and " +
        "checks GpuFileSourceScanExec. See https://github.com/NVIDIA/cudf-spark/issues/15465. " +
        "Recovery trigger: the Spark test accepts the GPU V1 scan node; P2."))
}
