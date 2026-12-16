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

import java.lang.management.ManagementFactory
import java.util.concurrent.{LinkedBlockingQueue, ScheduledFuture, ScheduledThreadPoolExecutor,
  TimeUnit}
import javax.management.{ListenerNotFoundException, Notification, NotificationEmitter}
import javax.management.openmbean.{CompositeDataSupport, CompositeType, OpenType, SimpleType}

import scala.collection.JavaConverters._
import scala.collection.mutable.ArrayBuffer
import scala.util.Try

import com.sun.management.GarbageCollectionNotificationInfo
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
      events += _, () => gcs += scheduler.nowMs, () => Map.empty)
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
      }, () => Map.empty)
    trigger.onExecutionEnd()
    // the first GC, then the second at 2,000 ms, which waits until 10 s after 1,200 ms
    scheduler.runNext()
    scheduler.runNext()
    scheduler.runNext()
    assertResult(Seq(1000L, 11200L))(gcs)
    assert(scheduler.tasks.isEmpty)
  }

  test("a System.gc() that another caller ran inside the interval delays the next forced GC, " +
      "and the late report of the trigger's own GC does not") {
    val scheduler = new FakeScheduler
    val gcs = new ArrayBuffer[Long]()
    // one collector runs every GC, and numbers each by its count
    val trigger = new DriverGcTrigger(1000, 10000, () => scheduler.nowMs, scheduler, _ => (),
      () => {
        gcs += scheduler.nowMs
        scheduler.nowMs += 200
      }, () => Map("old" -> gcs.size.toLong))
    trigger.onExecutionEnd()
    scheduler.runNext()
    // the JVM reports the trigger's collection 1 after the call returned at 1,200 ms
    scheduler.nowMs = 1300
    trigger.onGcEnd("old", 1, systemGc = true)
    trigger.onExecutionEnd()
    // due at 2,300 ms, so it waits until 10 s after 1,200 ms
    scheduler.runNext()
    scheduler.runNext()
    // another caller's collection 3 ends at 15,000 ms, inside the interval after 11,400 ms
    scheduler.nowMs = 15000
    trigger.onGcEnd("old", 3, systemGc = true)
    trigger.onExecutionEnd()
    // due at 16,000 ms, so it waits until 10 s after 15,000 ms
    scheduler.runNext()
    scheduler.runNext()
    assertResult(Seq(1000L, 11200L, 25000L))(gcs)
    assert(scheduler.tasks.isEmpty)
  }

  test("the JVM reports a System.gc() to a listening trigger, and no other cause, until it " +
      "shuts down, and the collections before it listened count as reported") {
    val scheduler = new FakeScheduler
    val gcs = new ArrayBuffer[Long]()
    val reports = new LinkedBlockingQueue[String]()
    var count = 5L
    val trigger = new DriverGcTrigger(1000, 10000, () => scheduler.nowMs, scheduler, _ => (),
        () => gcs += scheduler.nowMs, () => Map("old" -> count)) {
      override private[rapids] def onGcEnd(collector: String, collectionId: Long,
          systemGc: Boolean): Unit = if (systemGc) reports.add(collector)
    }
    // a young collection's report, with the items the JVM gives every report
    val info = new CompositeType("gcInfo", "gcInfo", Array("id"), Array("id"),
      Array[OpenType[_]](SimpleType.LONG))
    val items = Array("gcName", "gcCause", "gcInfo")
    val young = new Notification(GarbageCollectionNotificationInfo.GARBAGE_COLLECTION_NOTIFICATION,
      this, 1)
    young.setUserData(new CompositeDataSupport(new CompositeType("gc", "gc", items, items,
      Array[OpenType[_]](SimpleType.STRING, SimpleType.STRING, info)), items,
      Array[AnyRef]("young", "G1 Evacuation Pause",
        new CompositeDataSupport(info, Array("id"), Array[AnyRef](Long.box(1L))))))
    trigger.handleNotification(young, null)
    assert(reports.isEmpty, "a collection of another cause reached the trigger as a System.gc()")
    DriverGcTrigger.listen(trigger)
    try {
      // collection 6 ends after the trigger listens, and its report has not come
      count = 6
      trigger.onExecutionEnd()
      scheduler.runNext()
      assert(gcs.isEmpty, "a GC that did not wait for the report of collection 6")
      System.gc()
      assert(reports.poll(30, TimeUnit.SECONDS) != null, "no System.gc() reached the trigger")
    } finally {
      DriverGcTrigger.shutdown()
    }
    ManagementFactory.getGarbageCollectorMXBeans.asScala.foreach {
      case emitter: NotificationEmitter =>
        intercept[ListenerNotFoundException](emitter.removeNotificationListener(trigger))
      case _ =>
    }
  }

  /** Takes `trigger` off each collector that still reports to it, and says whether one did. */
  private def stillListening(trigger: DriverGcTrigger): Boolean =
    ManagementFactory.getGarbageCollectorMXBeans.asScala.collect {
      case emitter: NotificationEmitter =>
        try {
          emitter.removeNotificationListener(trigger)
          true
        } catch {
          case _: ListenerNotFoundException => false
        }
    }.contains(true)

  test("a trigger that listens in place of another takes the other off the JVM's reports") {
    def newTrigger() = new DriverGcTrigger(1000, 10000, () => 0L, new FakeScheduler, _ => (),
      () => (), () => Map.empty)
    val earlier = newTrigger()
    try {
      DriverGcTrigger.listen(earlier)
      DriverGcTrigger.listen(newTrigger())
    } finally {
      DriverGcTrigger.shutdown()
    }
    assert(!stillListening(earlier), "the JVM still reports to the trigger that was replaced")
  }

  test("shutdown takes the trigger off the JVM's reports when stopping its thread fails") {
    val scheduler = new FakeScheduler {
      override def shutdownNow(): java.util.List[Runnable] = throw new SecurityException("denied")
    }
    val trigger = new DriverGcTrigger(1000, 10000, () => 0L, scheduler, _ => (), () => (),
      () => Map.empty)
    DriverGcTrigger.listen(trigger)
    val stopped = Try(DriverGcTrigger.shutdown())
    // before the checks, so that a failed check leaves no listener for later tests
    val listening = stillListening(trigger)
    assert(stopped.failed.toOption.exists(_.isInstanceOf[SecurityException]), stopped)
    assert(!listening, "the JVM still reports to the trigger")
  }

  test("a GC that comes due before a collection's report waits for the report, which can " +
      "restart the interval") {
    val scheduler = new FakeScheduler
    val gcs = new ArrayBuffer[Long]()
    var others = 0L
    val trigger = new DriverGcTrigger(1000, 10000, () => scheduler.nowMs, scheduler, _ => (),
      () => gcs += scheduler.nowMs, () => Map("old" -> (gcs.size + others)))
    trigger.markReportedNow()
    trigger.onExecutionEnd()
    // another caller's collection 1 ends just before the GC comes due at 1,000 ms
    others = 1
    scheduler.runNext()
    // its report, a System.gc()'s, comes at 1,003 ms
    scheduler.nowMs = 1003
    trigger.onGcEnd("old", 1, systemGc = true)
    while (gcs.isEmpty && scheduler.nowMs < 20000) {
      scheduler.runNext()
    }
    assertResult(Seq(11003L))(gcs)
  }

  test("a due GC waits at most a second for a report that does not come, and a report of any " +
      "cause counts") {
    val scheduler = new FakeScheduler
    val gcs = new ArrayBuffer[Long]()
    var young = 0L
    val trigger = new DriverGcTrigger(1000, 10000, () => scheduler.nowMs, scheduler, _ => (),
      () => gcs += scheduler.nowMs, () => Map("old" -> gcs.size.toLong, "young" -> young))
    trigger.markReportedNow()
    // young collection 1, whose report never comes
    young = 1
    trigger.onExecutionEnd()
    while (gcs.isEmpty && scheduler.nowMs < 10000) {
      scheduler.runNext()
    }
    assertResult(Seq(1000L + DriverGcTrigger.MAX_REPORT_WAIT_MS))(gcs)
    trigger.onGcEnd("old", 1, systemGc = true)
    // the next GC does not wait for that report again
    scheduler.nowMs = 20000
    trigger.onExecutionEnd()
    scheduler.runNext()
    trigger.onGcEnd("old", 2, systemGc = true)
    // young collection 2 ends just before the next GC comes due, and its report comes 3 ms later
    young = 2
    scheduler.nowMs = 40000
    trigger.onExecutionEnd()
    scheduler.runNext()
    scheduler.nowMs = 41003
    trigger.onGcEnd("young", 2, systemGc = false)
    scheduler.runNext()
    assertResult(Seq(1000L + DriverGcTrigger.MAX_REPORT_WAIT_MS, 21000L,
      41000L + DriverGcTrigger.REPORT_CHECK_MS))(gcs)
  }

  test("another caller's collection that ends after a forced GC returns, and before the " +
      "trigger reads the counts, starts the interval at its end") {
    val scheduler = new FakeScheduler
    val gcs = new ArrayBuffer[Long]()
    var count = 0L
    val trigger = new DriverGcTrigger(1000, 10000, () => scheduler.nowMs, scheduler, _ => (),
      () => {
        gcs += scheduler.nowMs
        count += 1
      }, () => {
        // collection 2 ends 500 ms after the trigger's collection 1 returned
        if (count == 1) {
          scheduler.nowMs += 500
          count = 2
        }
        Map("old" -> count)
      })
    trigger.markReportedNow()
    trigger.onExecutionEnd()
    scheduler.runNext()
    // both reports come after the trigger read the counts, which include both collections
    trigger.onGcEnd("old", 1, systemGc = true)
    trigger.onGcEnd("old", 2, systemGc = true)
    trigger.onExecutionEnd()
    scheduler.runNext()
    scheduler.runNext()
    assertResult(Seq(1000L, 11500L))(gcs)
  }

  test("a report check that runs late ends the wait once a second has passed since it began") {
    val scheduler = new FakeScheduler
    val gcs = new ArrayBuffer[Long]()
    var count = 0L
    val trigger = new DriverGcTrigger(1000, 10000, () => scheduler.nowMs, scheduler, _ => (),
      () => gcs += scheduler.nowMs, () => Map("old" -> count))
    trigger.markReportedNow()
    // collection 1, whose report never comes
    count = 1
    trigger.onExecutionEnd()
    scheduler.runNext()
    // the check asked for 10 ms later runs 1,100 ms later
    scheduler.nowMs = 2100
    scheduler.tasks.remove(0)._2.run()
    assertResult(Seq(2100L))(gcs)
  }

  test("a GC whose count read fails leaves the next SQL execution end to ask for a GC") {
    val scheduler = new FakeScheduler
    var failing = true
    val trigger = new DriverGcTrigger(1000, 10000, () => scheduler.nowMs, scheduler, _ => (),
      () => (), () => {
        if (failing) {
          failing = false
          throw new IllegalStateException("no count")
        }
        Map.empty
      })
    trigger.onExecutionEnd()
    // as a real scheduler does, which keeps what its task throws
    Try(scheduler.runNext())
    trigger.onExecutionEnd()
    assert(scheduler.tasks.nonEmpty, "the later end asked for no GC")
  }
}
