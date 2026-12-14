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

import ai.rapids.cudf.{DType, Scalar}
import com.nvidia.spark.rapids.Arm.withResource
import org.scalatest.funsuite.AnyFunSuite

class RetryableScalarSuite extends AnyFunSuite {

  private def verifyClearCheckpointClosesDistinctEqualScalar(makeScalar: () => Scalar): Unit = {
    var first: Scalar = null
    var second: Scalar = null
    withResource(new RetryableScalar) { state =>
      first = makeScalar()
      state.update(Some(first))
      state.checkpoint()

      second = makeScalar()
      assert(first ne second)
      assert(first == second)
      state.update(Some(second))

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
      assert(first ne second)
      assert(first == second)
      state.update(Some(second))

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
}
