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

import java.util.concurrent.{Callable, ConcurrentLinkedQueue, CountDownLatch, Executors, TimeUnit}

import org.scalatest.funsuite.AnyFunSuite

/**
 * `SpillableDeviceStore.spill` must not stop at handles that return 0 while other handles can
 * still be spilled. The handles are fakes with no device memory, and the store records its
 * device synchronize instead of running it.
 */
class SpillTopUpSuite extends AnyFunSuite {
  private val handleSize = 64L * 1024 * 1024
  private val timeoutSeconds = 30L

  private class TestDeviceStore(events: ConcurrentLinkedQueue[String] = new ConcurrentLinkedQueue)
      extends SpillableDeviceStore {
    override protected def synchronizeDevice(): Unit = {
      events.add("synchronize")
    }
  }

  /**
   * A device handle that spills like a real one: `spill` claims the handle by setting
   * `spilling`, and `releaseSpilled` frees the device data and clears it.
   *
   * @param yieldsSpill false for a handle that passes `spillable` but returns 0 from `spill`,
   *                    as a handle does when its refcount rises after the check
   * @param failsSpill true for a handle whose spill fails after claiming it, which, like a
   *                   failed device spill, keeps `spilling` set and sets `spillFailed`
   * @param events where `releaseSpilled` records that it ran
   */
  private class DeviceHandle(
      priority: Long,
      yieldsSpill: Boolean = true,
      failsSpill: Boolean = false,
      events: ConcurrentLinkedQueue[String] = new ConcurrentLinkedQueue)
      extends DeviceSpillableHandle[AutoCloseable] {
    override val approxSizeInBytes: Long = handleSize
    private[spill] override var dev: Option[AutoCloseable] = Some(new AutoCloseable {
      override def close(): Unit = ()
    })
    taskPriority = priority
    @volatile var spillCalls: Int = 0
    @volatile var spilled: Boolean = false
    // Called after each `spillable` check, outside the handle lock
    @volatile var afterSpillableCheck: () => Unit = () => ()

    private[spill] override def spillable: Boolean = {
      val result = super.spillable
      afterSpillableCheck()
      result
    }

    override def spill(): Long = {
      spillCalls += 1
      val thisThreadSpills = synchronized {
        if (yieldsSpill && !closed && dev.isDefined && !spilling) {
          spilling = true
          true
        } else {
          false
        }
      }
      if (thisThreadSpills && failsSpill) {
        synchronized {
          spillFailed = true
        }
        throw new IllegalStateException("injected spill failure")
      } else if (thisThreadSpills) {
        spilled = true
        approxSizeInBytes
      } else {
        0L
      }
    }

    override def releaseSpilled(): Unit = synchronized {
      events.add(s"release $taskPriority")
      if (spillFailed) {
        // A failed spill keeps the device data
        spillFailed = false
      } else {
        dev = None
      }
      spilling = false
    }

    override def doClose(): Unit = synchronized {
      dev = None
    }
  }

  private def withStore(handles: DeviceHandle*)(body: TestDeviceStore => Unit): Unit = {
    val store = new TestDeviceStore
    handles.foreach(store.track)
    try {
      body(store)
    } finally {
      store.close()
    }
  }

  test("a handle that spills nothing does not hide the next spillable handle") {
    val stuck = new DeviceHandle(priority = 0, yieldsSpill = false)
    val ready = new DeviceHandle(priority = 1)
    withStore(stuck, ready) { store =>
      assertResult(handleSize)(store.spill(handleSize))
      assertResult(1)(stuck.spillCalls)
      assert(ready.spilled)
    }
  }

  test("a planner that loses a handle to another planner spills the next handle") {
    val first = new DeviceHandle(priority = 0)
    val second = new DeviceHandle(priority = 1)
    val planned = new CountDownLatch(1)
    val resume = new CountDownLatch(1)
    val executor = Executors.newSingleThreadExecutor()
    withStore(first, second) { store =>
      try {
        // The other planner selects the first handle while it is still ready, then waits
        first.afterSpillableCheck = () => {
          if (planned.getCount > 0) {
            planned.countDown()
            assert(resume.await(timeoutSeconds, TimeUnit.SECONDS))
          }
        }
        val otherPlanner = executor.submit(new Callable[Long] {
          override def call(): Long = store.spill(handleSize)
        })
        assert(planned.await(timeoutSeconds, TimeUnit.SECONDS))
        first.afterSpillableCheck = () => ()
        // This thread plans the same handle, spills it and releases it
        assertResult(handleSize)(store.spill(handleSize))
        assert(first.spilled)
        assert(!second.spilled)
        resume.countDown()
        // The other planner's spill of the first handle returns 0, so it must go on
        assertResult(handleSize)(otherPlanner.get(timeoutSeconds, TimeUnit.SECONDS))
        assertResult(2)(first.spillCalls)
        assert(second.spilled)
      } finally {
        resume.countDown()
        executor.shutdownNow()
      }
    }
  }

  test("a store whose handles all spill nothing reports 0 after trying each once") {
    val handles = (0 until 3).map(i => new DeviceHandle(priority = i, yieldsSpill = false))
    withStore(handles: _*) { store =>
      assertResult(0L)(store.spill(handleSize))
      handles.foreach { handle =>
        assertResult(1)(handle.spillCalls)
      }
    }
  }

  test("handles spilled in earlier rounds are released once after a later round throws") {
    val events = new ConcurrentLinkedQueue[String]()
    val spilledFirst = new DeviceHandle(priority = 0, events = events)
    val stuck = new DeviceHandle(priority = 1, yieldsSpill = false, events = events)
    val failing = new DeviceHandle(priority = 2, failsSpill = true, events = events)
    val store = new TestDeviceStore(events)
    Seq(spilledFirst, stuck, failing).foreach(store.track)
    try {
      // Round 1 selects the first two handles and spills only the first, so round 2 selects
      // the third, whose spill throws
      val error = intercept[IllegalStateException] {
        store.spill(2 * handleSize)
      }
      assertResult("injected spill failure")(error.getMessage)
      assertResult(1)(failing.spillCalls)
      // One synchronize, then each handle owned by the call is released once
      assertResult(Seq("synchronize", "release 0", "release 2")) {
        events.toArray(new Array[String](0)).toSeq
      }
      assert(spilledFirst.dev.isEmpty)
      assert(!spilledFirst.spilling)
      assert(failing.dev.isDefined)
      assert(!failing.spilling)
    } finally {
      store.close()
    }
  }
}
