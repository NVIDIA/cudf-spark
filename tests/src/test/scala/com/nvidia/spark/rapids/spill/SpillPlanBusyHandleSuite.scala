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

package com.nvidia.spark.rapids.spill

import org.scalatest.funsuite.AnyFunSuite

/**
 * Spill planning around a device handle that another thread is already spilling. The handles
 * are fakes with no device memory, so the suite needs no GPU.
 */
class SpillPlanBusyHandleSuite extends AnyFunSuite {
  private class DeviceHandle extends DeviceSpillableHandle[AutoCloseable] {
    override val approxSizeInBytes: Long = 64L * 1024 * 1024
    private[spill] override var dev: Option[AutoCloseable] = Some(new AutoCloseable {
      override def close(): Unit = ()
    })
    var calls: Int = 0

    override def spill(): Long = {
      calls += 1
      if (spilling) 0L else approxSizeInBytes
    }

    override def doClose(): Unit = {
      dev = None
    }
  }

  test("a spill in progress must not hide the next available device buffer") {
    val busy = new DeviceHandle
    val ready = new DeviceHandle
    // The busy handle is first in spill order
    busy.taskPriority = 0
    ready.taskPriority = 1
    // Another thread has copied it to host but has not yet released it after its synchronize
    busy.spilling = true
    val store = new SpillableDeviceStore
    store.track(busy)
    store.track(ready)
    try {
      val plan = new store.SpillPlan()
      store.addToSpillPlan(plan, store.handlesInSpillOrder(), ready.approxSizeInBytes)
      assertResult(ready.approxSizeInBytes)(plan.trySpill())
      assertResult(0)(busy.calls)
      assertResult(1)(ready.calls)
    } finally {
      busy.spilling = false
      store.close()
    }
  }
}
