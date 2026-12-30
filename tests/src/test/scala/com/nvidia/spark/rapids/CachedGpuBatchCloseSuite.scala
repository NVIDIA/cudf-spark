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

package com.nvidia.spark.rapids

import scala.collection.mutable

import com.nvidia.spark.rapids.Arm.withResource
import org.scalatest.funsuite.AnyFunSuite

class CachedGpuBatchCloseSuite extends AnyFunSuite {
  private class TrackedBatch extends JustRowsColumnarBatch(1) {
    var closes = 0

    override def close(): Unit = closes += 1
  }

  // Supply already cached batches without constructing native cuDF tables.
  private def cached(batches: SpillableColumnarBatch*): CachedGpuBatchIterator = {
    val pending = mutable.Queue.empty[SpillableColumnarBatch]
    pending ++= batches
    classOf[CachedGpuBatchIterator].getConstructor(classOf[mutable.Queue[_]]).newInstance(pending)
  }

  test("closing a cached iterator exhausts it and closes each pending batch once") {
    val first = new TrackedBatch
    val second = new TrackedBatch
    withResource(cached(first, second)) { iter =>
      assert(iter.hasNext)
      iter.close()
      assert(!iter.hasNext)
      intercept[NoSuchElementException](iter.next())
      iter.close()
      assert(first.closes == 1)
      assert(second.closes == 1)
    }
  }

  test("a close failure still exhausts the iterator and closes the remaining batches") {
    val failure = new IllegalStateException("injected close failure")
    val first = new TrackedBatch {
      override def close(): Unit = {
        super.close()
        throw failure
      }
    }
    val second = new TrackedBatch
    val iter = cached(first, second)
    assert(intercept[IllegalStateException](iter.close()) eq failure)
    assert(!iter.hasNext)
    intercept[NoSuchElementException](iter.next())
    iter.close()
    assert(first.closes == 1)
    assert(second.closes == 1)
  }
}
