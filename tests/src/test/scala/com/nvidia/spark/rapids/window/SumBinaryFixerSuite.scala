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

package com.nvidia.spark.rapids.window

import java.math.BigInteger

import ai.rapids.cudf.ColumnVector
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RmmSparkRetrySuiteBase

import org.apache.spark.sql.types.{DecimalType, LongType}

class SumBinaryFixerSuite extends RmmSparkRetrySuiteBase {
  // ANSI integral running sums accumulate in this wide type until the carry is
  // added back and the full prefix is range-checked by the cast to the result type.
  private val ansiInternalType = DecimalType(38, 0)

  private def decimal128Column(values: BigInteger*): ColumnVector =
    ColumnVector.decimalFromBigInt(0, values: _*)

  Seq((Long.MaxValue, 1L), (Long.MinValue, -1L)).foreach { case (previous, next) =>
    test(s"ANSI running sum detects masked cross-batch overflow: $previous + $next") {
      withResource(new SumBinaryFixer(LongType, isAnsi = true, ansiInternalType)) { fixer =>
        withResource(decimal128Column(BigInteger.valueOf(previous))) { firstBatch =>
          withResource(fixer.fixUp(Right(false), None, firstBatch)) { _ => }
        }
        // Both batch-local sums are valid. Only the first row continues the previous partition.
        withResource(decimal128Column(BigInteger.valueOf(next), BigInteger.ZERO)) { secondBatch =>
          withResource(ColumnVector.fromBooleans(true, false)) { mask =>
            val error = intercept[ArithmeticException] {
              withResource(fixer.fixUp(Left(mask), None, secondBatch)) { _ => }
            }
            assert(error.getMessage.toLowerCase.contains("overflow"))
          }
        }
      }
    }

    test(s"ANSI running sum ignores overflow outside the partition mask: $previous") {
      withResource(new SumBinaryFixer(LongType, isAnsi = true, ansiInternalType)) { fixer =>
        withResource(decimal128Column(BigInteger.valueOf(previous))) { firstBatch =>
          withResource(fixer.fixUp(Right(false), None, firstBatch)) { _ => }
        }
        withResource(
          decimal128Column(null, BigInteger.ZERO, BigInteger.valueOf(next))) { secondBatch =>
          withResource(ColumnVector.fromBooleans(true, true, false)) { mask =>
            withResource(fixer.fixUp(Left(mask), None, secondBatch)) { result =>
              withResource(result.copyToHost()) { host =>
                assert(host.getLong(0) == previous)
                assert(host.getLong(1) == previous)
                assert(host.getLong(2) == next)
              }
            }
          }
        }
      }
    }

    test(s"non-ANSI running sum wraps across batches: $previous + $next") {
      withResource(new SumBinaryFixer(LongType, isAnsi = false, LongType)) { fixer =>
        withResource(ColumnVector.fromLongs(previous)) { firstBatch =>
          withResource(fixer.fixUp(Right(false), None, firstBatch)) { _ => }
        }
        withResource(ColumnVector.fromLongs(next, 0L)) { secondBatch =>
          withResource(ColumnVector.fromBooleans(true, false)) { mask =>
            withResource(fixer.fixUp(Left(mask), None, secondBatch)) { result =>
              withResource(result.copyToHost()) { host =>
                assert(host.getLong(0) == previous + next)
                assert(host.getLong(1) == 0L)
              }
            }
          }
        }
      }
    }
  }
}
