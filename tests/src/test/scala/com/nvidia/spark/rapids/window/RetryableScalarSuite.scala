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

import ai.rapids.cudf.{BinaryOp, ColumnVector, DType, Scalar}
import com.nvidia.spark.rapids.Arm.withResource
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.types.LongType

class RetryableScalarSuite extends AnyFunSuite {

  private def verifyClearCheckpointClosesDistinctEqualScalar(makeScalar: () => Scalar): Unit = {
    var first: Scalar = null
    var second: Scalar = null
    withResource(new RetryableScalar) { state =>
      first = makeScalar()
      state.update(Some(first))
      state.checkpoint()

      second = makeScalar()
      state.update(Some(second))
      assert(first ne second)
      assert(first == second)

      assert(first.getScalarHandle !== 0L)
      assert(second.getScalarHandle !== 0L)

      state.clearCheckpoint()
      assert(first.getScalarHandle === 0L)
      assert(second.getScalarHandle !== 0L)
      assert(state.get.exists(_ eq second))
    }
    assert(second.getScalarHandle === 0L)
  }

  test("clearCheckpoint closes replaced checkpointed scalar even when equal-valued") {
    verifyClearCheckpointClosesDistinctEqualScalar(() => Scalar.fromBool(false))
    verifyClearCheckpointClosesDistinctEqualScalar(() => Scalar.fromNull(DType.INT32))
  }

  test("restore closes updated current scalar even when equal-valued") {
    var first: Scalar = null
    var second: Scalar = null
    withResource(new RetryableScalar) { state =>
      first = Scalar.fromBool(false)
      state.update(Some(first))
      state.checkpoint()

      second = Scalar.fromBool(false)
      state.update(Some(second))
      assert(first ne second)
      assert(first == second)

      state.restore()
      assert(second.getScalarHandle === 0L)
      assert(first.getScalarHandle !== 0L)
      assert(state.get.exists(_ eq first))
    }
    assert(first.getScalarHandle === 0L)
  }

  test("repeated update under active checkpoint closes superseded equal-valued scalar") {
    var first: Scalar = null
    var second: Scalar = null
    var third: Scalar = null
    withResource(new RetryableScalar) { state =>
      first = Scalar.fromBool(false)
      state.update(Some(first))
      state.checkpoint()

      second = Scalar.fromBool(false)
      state.update(Some(second))
      assert(first.getScalarHandle !== 0L)
      assert(second.getScalarHandle !== 0L)

      third = Scalar.fromBool(false)
      state.update(Some(third))
      assert(first.getScalarHandle !== 0L)
      assert(second.getScalarHandle === 0L)
      assert(third.getScalarHandle !== 0L)

      state.clearCheckpoint()
      assert(first.getScalarHandle === 0L)
      assert(third.getScalarHandle !== 0L)
      assert(state.get.exists(_ eq third))
    }
    assert(third.getScalarHandle === 0L)
  }

  test("close closes both distinct equal-valued current and checkpointed scalars") {
    var first: Scalar = null
    var second: Scalar = null
    withResource(new RetryableScalar) { state =>
      first = Scalar.fromBool(false)
      state.update(Some(first))
      state.checkpoint()

      second = Scalar.fromBool(false)
      state.update(Some(second))
    }
    assert(first.getScalarHandle === 0L)
    assert(second.getScalarHandle === 0L)
  }

  test("close closes shared current and checkpointed scalar once") {
    var scalar: Scalar = null
    withResource(new RetryableScalar) { state =>
      scalar = Scalar.fromBool(false)
      state.update(Some(scalar))
      state.checkpoint()
    }
    assert(scalar.getScalarHandle === 0L)
  }

  test("update with same scalar instance does not close it") {
    var scalar: Scalar = null
    withResource(new RetryableScalar) { state =>
      scalar = Scalar.fromBool(false)
      state.update(Some(scalar))
      state.update(Some(scalar))
      assert(scalar.getScalarHandle !== 0L)
      assert(state.get.exists(_ eq scalar))
    }
    assert(scalar.getScalarHandle === 0L)
  }

  private def verifyScalarUnsupportedByEquals(makeScalar: () => Scalar): Unit = {
    var first: Scalar = null
    var second: Scalar = null
    withResource(new RetryableScalar) { state =>
      first = makeScalar()
      state.update(Some(first))
      state.checkpoint()

      second = makeScalar()
      state.update(Some(second))
      assert(first ne second)
      intercept[IllegalStateException] {
        first.equals(second)
      }

      state.restore()
      assert(second.getScalarHandle === 0L)
      assert(first.getScalarHandle !== 0L)
      assert(state.get.exists(_ eq first))

      state.checkpoint()
      second = makeScalar()
      state.update(Some(second))
      state.clearCheckpoint()
      assert(first.getScalarHandle === 0L)
      assert(second.getScalarHandle !== 0L)
      assert(state.get.exists(_ eq second))
    }
    assert(second.getScalarHandle === 0L)
  }

  test("handles scalars whose Scalar.equals throws IllegalStateException") {
    verifyScalarUnsupportedByEquals { () =>
      Scalar.durationFromLong(DType.DURATION_MICROSECONDS, 42L)
    }
    verifyScalarUnsupportedByEquals { () =>
      withResource(ColumnVector.fromInts(1)) { col =>
        Scalar.structFromColumnViews(col)
      }
    }
  }

  test("update(None), repeated checkpoint, and no-op restore/clearCheckpoint transitions") {
    var first: Scalar = null
    var second: Scalar = null
    withResource(new RetryableScalar) { state =>
      // No-op restore and clearCheckpoint when no checkpoint is active.
      first = Scalar.fromBool(false)
      state.update(Some(first))
      state.restore()
      state.clearCheckpoint()
      assert(first.getScalarHandle !== 0L)
      assert(state.get.exists(_ eq first))

      // update(None) under checkpoint keeps checkpointed open for restore, and clearCheckpoint
      // closes it.
      state.checkpoint()
      state.update(None)
      assert(first.getScalarHandle !== 0L)
      assert(state.get.isEmpty)
      state.restore()
      assert(first.getScalarHandle !== 0L)
      assert(state.get.exists(_ eq first))

      // Repeated checkpoint closes previously checkpointed scalar when current moved on.
      state.checkpoint()
      second = Scalar.fromBool(false)
      state.update(Some(second))
      state.checkpoint()
      assert(first.getScalarHandle === 0L)
      assert(second.getScalarHandle !== 0L)

      state.update(None)
      state.clearCheckpoint()
      assert(second.getScalarHandle === 0L)
      assert(state.get.isEmpty)
    }
  }

  test("checkpoint after a swap releases the old collector's checkpoint") {
    val op = new GpuUnboundToUnboundWindowWithFixer {
      override def newUnboundedToUnboundedFixer: BatchedUnboundedToUnboundedWindowFixer =
        new BatchedUnboundedToUnboundedBinaryFixer(BinaryOp.NULL_MAX, LongType)
    }
    withResource(new FixerPair(op)) { pair =>
      val first = Scalar.fromLong(1L)
      withResource(first) { _ => pair.updateState(first) }
      pair.checkpoint()
      pair.swap()
      pair.checkpoint()
      // The old collector still needs its current value for fix-up until the next swap.
      assert(first.getScalarHandle !== 0L)
      pair.swap()
      assert(first.getScalarHandle === 0L)
    }
  }

  test("count restore only consumes an active checkpoint once") {
    withResource(new CountUnboundedToUnboundedFixer(errorOnOverflow = false)) { count =>
      def assertCount(expected: Long): Unit = {
        withResource(ColumnVector.fromLongs(0L)) { input =>
          withResource(count.fixUp(Right(true), input)) { output =>
            withResource(output.getScalarElement(0)) { value =>
              assertResult(expected)(value.getLong)
            }
          }
        }
      }

      withResource(Scalar.fromLong(1L)) { one =>
        count.updateState(one)
        count.restore()
        assertCount(1L)

        count.reset()
        count.checkpoint()
        count.updateState(one)
        count.restore()
        count.updateState(one)
        assertCount(1L)

        count.checkpoint()
        count.updateState(one)
        count.restore()
        assertCount(1L)
        count.updateState(one)
        count.restore()
        assertCount(2L)

        count.checkpoint()
        count.updateState(one)
        count.clearCheckpoint()
        count.restore()
        assertCount(3L)
      }
    }
  }
}
