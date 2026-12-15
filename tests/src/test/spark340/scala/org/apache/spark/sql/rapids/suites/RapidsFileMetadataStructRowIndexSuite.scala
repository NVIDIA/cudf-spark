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
{"spark":["340","350","400","420"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.suites

import org.scalactic.source.Position
import org.scalatest.Tag

import org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
import org.apache.spark.sql.rapids.utils.{BackendTestSettings, RapidsSQLTestsTrait}

// SPARK-43039 renamed the suite and moved it to the parquet package in Spark 3.5.
class RapidsFileMetadataStructRowIndexSuite
    extends RowIndexSuiteShim.Upstream with RapidsSQLTestsTrait {
  override protected def suiteSettings: BackendTestSettings = RapidsFileMetadataStructRowIndexSuite

  override protected def test(testName: String, testTags: Tag*)(testFun: => Any)(implicit
      pos: Position): Unit = {
    super.test(testName, testTags: _*) {
      def checkResult(allowed: String, required: String*): Unit = {
        val key = "spark.rapids.sql.test.allowedNonGpu"
        ExecutionPlanCaptureCallback.startCapture()
        try {
          withSQLConf(key -> s"${spark.conf.get(key)},$allowed")(testFun)
          // Check the result query, so a GPU write during setup cannot satisfy the assertion.
          val plan = ExecutionPlanCaptureCallback.getResultsWithTimeout().lastOption
            .getOrElse(fail(s"No executed query for $testName"))
          ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuDataWritingCommandExec")
          ExecutionPlanCaptureCallback.assertNotContain(plan, "DataWritingCommandExec")
          required.foreach(name => ExecutionPlanCaptureCallback.assertContains(plan, name))
          info(s"Verified result operators: ${required.mkString(", ")}")
        } finally {
          ExecutionPlanCaptureCallback.endCapture()
        }
      }

      testName match {
        // Hidden file metadata needs a CPU scan (#7458, #6385).
        case name if name.startsWith("parquet (") && (
            name.endsWith(" - read _metadata.row_index") ||
              name.endsWith(" - use mixed case for column name")) =>
          checkResult("FileSourceScanExec", "GpuFilterExec", "GpuHashAggregateExec")
        case "unsupported file format - read _metadata struct" =>
          checkResult("FileSourceScanExec", "GpuProjectExec")
        case "read user created _metadata.row_index column" =>
          // Writing the metadata struct includes a timestamp in a non-UTC test session.
          // The subsequent distinct count reads an ordinary Parquet column on the GPU.
          checkResult("FileSourceScanExec,DataWritingCommandExec,WriteFilesExec",
            "GpuFileSourceScanExec", "GpuHashAggregateExec")
        case _ => testFun
      }
    }
  }
}

object RapidsFileMetadataStructRowIndexSuite extends BackendTestSettings {
  override def strictGpuValidation: Boolean = true

  private val rowIndex = KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/17350 - " +
    "GPU Parquet reads do not populate the temporary column with generated row indexes.")
  enableSuite[RapidsFileMetadataStructRowIndexSuite]
    .exclude("reading _tmp_metadata_row_index - not present in a table", rowIndex)
    .exclude("reading _tmp_metadata_row_index - present in a table", rowIndex)
}
