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

package org.apache.spark.sql.rapids.suites

import org.apache.spark.sql.execution.datasources.orc.OrcSourceV2Suite
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}

class RapidsOrcSourceV2Suite
    extends OrcSourceV2Suite with RapidsSQLTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsOrcSourceV2Suite
}

object RapidsOrcSourceV2Suite
    extends SuiteTestSettings[RapidsOrcSourceV2Suite](strictGpuValidation = false) {
  suite
    .exclude("Propagate Hadoop configs from orc options to underlying file system",
      KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/11602. " +
        "Recovery trigger: GPU ORC writes propagate data-source options; P1."))
    .exclude("SPARK-31284: compatibility with Spark 2.4 in reading timestamps",
      KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15471. " +
        "Recovery trigger: GPU ORC legacy timestamp reads match Spark CPU; P0."))
    .exclude("SPARK-31284, SPARK-31423: rebasing timestamps in write",
      KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15473. " +
        "Recovery trigger: GPU ORC legacy timestamp round trips match Spark CPU; P0."))
    .exclude("Enforce direct encoding column-wise selectively",
      WONT_FIX_ISSUE("GPU ORC uses valid libcudf-selected encodings rather than the Spark ORC " +
        "selective direct-encoding option. See " +
        "https://github.com/NVIDIA/cudf-spark/issues/15469. " +
        "Recovery trigger: the GPU writer supports this tuning contract or falls back; P2."))
    .exclude("SPARK-36663: OrcUtils.toCatalystSchema should correctly handle " +
      "a column name which consists of only numbers",
      KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15472. " +
        "Recovery trigger: GPU ORC reader handles numeric-only field names; P0."))
}
