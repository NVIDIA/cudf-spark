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

import java.util.concurrent.{ScheduledFuture, ScheduledThreadPoolExecutor, TimeUnit}

import scala.collection.mutable.ArrayBuffer

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.scheduler.SparkListenerEvent

class DriverGcTriggerSuite extends AnyFunSuite {
  /** Runs the tasks the trigger schedules on the test's thread, at a clock that the test moves. */
  private class FakeScheduler extends ScheduledThreadPoolExecutor(1) {
    var nowMs = 0L
    val tasks = new ArrayBuffer[(Long, Runnable)]()

    override def schedule(command: Runnable, delay: Long, unit: TimeUnit): ScheduledFuture[_] = {
      tasks += ((nowMs + unit.toMillis(delay), command))
      null
    }

    /** Moves the clock to the earliest task's time, and runs that task. */
    def runNext(): Unit = {
      val next = tasks.minBy(_._1)
      tasks -= next
      nowMs = next._1
      next._2.run()
    }
  }

  test("ends that come while a GC waits share it and each post the event, and a trigger that " +
      "shut down does neither") {
    val scheduler = new FakeScheduler
    val events = new ArrayBuffer[SparkListenerEvent]()
    val gcs = new ArrayBuffer[Long]()
    val trigger = new DriverGcTrigger(1000, 10000, () => scheduler.nowMs, scheduler,
      events += _, () => gcs += scheduler.nowMs)
    trigger.onExecutionEnd()
    scheduler.nowMs = 500
    trigger.onExecutionEnd()
    assertResult(1)(scheduler.tasks.size)
    scheduler.runNext()
    assertResult(Seq(1000L))(gcs)
    assertResult(2)(events.size)
    assert(events.forall(!_.logEvent), "an event the event log would record")
    trigger.shutdown()
    trigger.onExecutionEnd()
    assert(scheduler.tasks.isEmpty && events.size == 2)
  }

  test("a GC waits until the interval after the last one ends, and an end during a GC gets a " +
      "GC of its own") {
    val scheduler = new FakeScheduler
    val gcs = new ArrayBuffer[Long]()
    lazy val trigger: DriverGcTrigger = new DriverGcTrigger(1000, 10000, () => scheduler.nowMs,
      scheduler, _ => (), () => {
        gcs += scheduler.nowMs
        if (gcs.size == 1) {
          // this GC started before the end, so it may not find what the execution let go of
          trigger.onExecutionEnd()
        }
        scheduler.nowMs += 200
      })
    trigger.onExecutionEnd()
    // the first GC, then the second at 2,000 ms, which waits until 10 s after 1,200 ms
    scheduler.runNext()
    scheduler.runNext()
    scheduler.runNext()
    assertResult(Seq(1000L, 11200L))(gcs)
    assert(scheduler.tasks.isEmpty)
  }
}
