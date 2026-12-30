/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

import org.apache.spark.sql.catalyst.expressions.MathExpressionsSuite
import org.apache.spark.sql.rapids.utils.{RapidsTestsTrait, SharedSuite, SuiteTestSettings}

class RapidsMathExpressionsSuite
    extends MathExpressionsSuite with RapidsTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsMathExpressionsSuite

  // Minimal inheritance - GPU verification is automatic!
}

object RapidsMathExpressionsSuite
    extends SuiteTestSettings[RapidsMathExpressionsSuite](strictGpuValidation = false) {
  suite
    .exclude("round/bround/floor/ceil",
      KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/issues/13747"))
}
