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

import com.nvidia.spark.rapids.VersionUtils

import org.apache.spark.sql.MetadataCacheV2Suite
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}

class RapidsMetadataCacheV2Suite
    extends MetadataCacheV2Suite
    with RapidsSQLTestsTrait
    with RapidsMetadataCacheRecoveryHintTests
    with SharedSuite {
  override protected def suiteSettings = RapidsMetadataCacheV2Suite

  // Spark 4 uses FAILED_READ_FILE.FILE_NOT_EXIST for both data source versions.
  override protected val expectRefreshHint: Boolean = VersionUtils.cmpSparkVersion(4, 0, 0) >= 0
}

object RapidsMetadataCacheV2Suite
    extends SuiteTestSettings[RapidsMetadataCacheV2Suite](strictGpuValidation = false)
