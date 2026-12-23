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

import org.apache.spark.sql.ApproximatePercentileQuerySuite
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}

class RapidsApproximatePercentileQuerySuite
    extends ApproximatePercentileQuerySuite with RapidsSQLTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsApproximatePercentileQuerySuite
}

object RapidsApproximatePercentileQuerySuite
    extends SuiteTestSettings[RapidsApproximatePercentileQuerySuite](strictGpuValidation = false) {
  suite
    .exclude("SPARK-32908: maximum target error in percentile_approx",
      KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/issues/14635"))
}
