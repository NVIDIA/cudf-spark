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

import org.apache.spark.sql.execution.datasources.OrcCodecSuite
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}

class RapidsOrcCodecSuite
    extends OrcCodecSuite with RapidsSQLTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsOrcCodecSuite
}

object RapidsOrcCodecSuite
    extends SuiteTestSettings[RapidsOrcCodecSuite](strictGpuValidation = false) {
  suite
    .exclude("write and read - file source orc - codec: lzo",
      KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15551. " +
        "Recovery trigger: GPU ORC supports LZO or safely falls back; P1."))
}
