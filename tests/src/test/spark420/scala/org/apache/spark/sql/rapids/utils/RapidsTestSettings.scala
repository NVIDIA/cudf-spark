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
{"spark":["420"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.utils

import org.apache.spark.sql.rapids.suites._

class RapidsTestSettings extends BackendTestSettings {
  override def strictGpuValidation: Boolean = true

  enableSuite[RapidsConditionalExpressionSuite]
  enableSuite[RapidsDataFrameTungstenSuite]
  enableSuite[RapidsDatasetUnpivotSuite]
  enableSuite[RapidsSubqueryHintPropagationSuite]
  enableSuite[RapidsOptimizeExpandQuerySuite]
  enableSuite[RapidsPushDownJoinThroughUnionSuite]
  enableSuite[RapidsInlineTableParsingImprovementsSuite]
  enableSuite[RapidsLateralColumnAliasSuite]
  enableSuite[RapidsParametersSuite]
  enableSuite[RapidsSQLFunctionSuite]
  enableSuite[RapidsSimpleMetricViewSuite]
  enableSuite[RapidsStringLiteralCoalescingSuite]
  enableSuite[RapidsDataFrameTransposeSuite]
  enableSuite[RapidsEmptyInSuite]
  enableSuite[RapidsTableLocationSuite]
  enableSuite[RapidsReplaceIntegerLiteralsWithOrdinalsDataframeSuite]
  enableSuite[RapidsReplaceIntegerLiteralsWithOrdinalsSqlSuite]
  enableSuite[RapidsRemoveRedundantWindowGroupLimitsSuite]
  enableSuite[RapidsInsertSortForLimitAndOffsetSuite]
  enableSuite[RapidsSegmentTreeWindowFunctionSuite]
    .exclude("a -- BinaryType MIN/MAX cross-block merge",
      KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/6299; " +
        "Recovery: re-enable when BinaryType MIN/MAX window support lands; P2"))
    .exclude("b -- BinaryType empty/NULL/single-zero distinction",
      KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/6299; " +
        "Recovery: re-enable when BinaryType MIN/MAX window support lands; P2"))
    .exclude("c -- BinaryType unsigned lexicographic ordering",
      KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/6299; " +
        "Recovery: re-enable when BinaryType MIN/MAX window support lands; P2"))
}
