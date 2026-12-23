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

package com.nvidia.spark.rapids.gsm

import org.scalatest.funsuite.AnyFunSuite

class GsmUtilSuite extends AnyFunSuite {

  private val MiB = 1L << 20

  test("mibOf rounds up and clamps negatives to 0") {
    assert(GsmUtil.mibOf(0L) === 0)
    assert(GsmUtil.mibOf(1L) === 1)
    assert(GsmUtil.mibOf(MiB) === 1)
    assert(GsmUtil.mibOf(MiB + 1) === 2)
    assert(GsmUtil.mibOf(-1L) === 0)
    assert(GsmUtil.mibOf(Long.MinValue) === 0)
    assert(GsmUtil.mibOf(Int.MaxValue.toLong * MiB) === Int.MaxValue)
  }

  test("toMiB rounds down and mibToBytes reverses it") {
    assert(GsmUtil.toMiB(MiB - 1) === 0L)
    assert(GsmUtil.toMiB(MiB) === 1L)
    assert(GsmUtil.toMiB(3 * MiB + 5) === 3L)
    assert(GsmUtil.mibToBytes(0L) === 0L)
    assert(GsmUtil.mibToBytes(3L) === 3 * MiB)
    assert(GsmUtil.toMiB(GsmUtil.mibToBytes(28000L)) === 28000L)
  }

  test("alignUp rounds up to a power-of-two multiple") {
    assert(GsmUtil.alignUp(0L, 4096L) === 0L)
    assert(GsmUtil.alignUp(1L, 4096L) === 4096L)
    assert(GsmUtil.alignUp(4096L, 4096L) === 4096L)
    assert(GsmUtil.alignUp(4097L, 4096L) === 8192L)
    assert(GsmUtil.alignUp(13L, 1L) === 13L)
    assert(GsmUtil.alignUp(13L, 8L) === 16L)
  }

  test("nanosToMillis rounds down; nanosToMillisDouble keeps the fraction") {
    assert(GsmUtil.nanosToMillis(999999L) === 0L)
    assert(GsmUtil.nanosToMillis(1999999L) === 1L)
    assert(GsmUtil.nanosToMillisDouble(1500000L) === 1.5)
    assert(GsmUtil.nanosToMillisDouble(0L) === 0.0)
  }

  test("gbPerSec is bytes per nanosecond and 0 for a non-positive duration") {
    assert(GsmUtil.gbPerSec(1000000000L, 1000000000L) === 1.0)
    assert(GsmUtil.gbPerSec(3000L, 1000L) === 3.0)
    assert(GsmUtil.gbPerSec(1000L, 0L) === 0.0)
    assert(GsmUtil.gbPerSec(1000L, -5L) === 0.0)
  }
}
