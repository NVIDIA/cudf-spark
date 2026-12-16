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

package org.apache.spark.sql.rapids

import org.scalatest.funsuite.AnyFunSuite

class GpuToTimestampSuite extends AnyFunSuite {

  test("default AM/PM hour applies only to hourless Spark formats") {
    Seq(
      ("a", "%p", true),
      ("mm:ss a", "%M:%S %p", true),
      ("hh:mm a", "hh:%M %p", false),
      ("HH:mm a", "%H:%M %p", false)
    ).foreach { case (sparkFormat, strfFormat, expected) =>
      assert(GpuToTimestamp.shouldUseDefaultAmPmHour(sparkFormat, strfFormat) == expected,
        s"unexpected default-hour decision for Spark format '$sparkFormat'")
    }
  }
}
