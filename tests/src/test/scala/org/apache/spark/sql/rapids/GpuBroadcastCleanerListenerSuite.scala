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

import scala.collection.mutable.ArrayBuffer

import org.mockito.ArgumentCaptor
import org.mockito.Mockito.{verify, when}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar.mock

import org.apache.spark.{CleanerListener, ContextCleaner, SparkContext}

class GpuBroadcastCleanerListenerSuite extends AnyFunSuite {
  test("the cleaner listener forwards each recorded GPU broadcast once, and nothing after the " +
      "driver plugin shuts down") {
    val cleaner = mock[ContextCleaner]
    val sc = mock[SparkContext]
    when(sc.cleaner).thenReturn(Some(cleaner))
    val forwarded = new ArrayBuffer[Long]()
    GpuBroadcastCleanerListener.init(sc, forwarded += _)
    try {
      GpuBroadcastCleanerListener.attach()
      val attached = ArgumentCaptor.forClass(classOf[CleanerListener])
      verify(cleaner).attachListener(attached.capture())
      Seq(7L, 8L).foreach(GpuBroadcastCleanerListener.register)
      Seq(5L, 7L, 7L).foreach(attached.getValue.broadcastCleaned)
      assertResult(GpuBroadcastCleanerListener.Tracking(awaitingCleaning = true, cleaned = 1L))(
        GpuBroadcastCleanerListener.tracking)
      GpuBroadcastCleanerListener.shutdown()
      attached.getValue.broadcastCleaned(8L)
      assertResult(Seq(7L))(forwarded)
      assertResult(GpuBroadcastCleanerListener.Tracking(awaitingCleaning = false, cleaned = 0L))(
        GpuBroadcastCleanerListener.tracking)
    } finally {
      GpuBroadcastCleanerListener.shutdown()
    }
  }

  test("the recorded ids say whether a GPU broadcast awaits its cleaning, and count each cleaned " +
      "id once") {
    val ids = new GpuBroadcastCleanerListener.TrackedIds
    Seq(7L, 8L).foreach(ids.add)
    assertResult(Seq(false, true, false))(Seq(5L, 7L, 7L).map(ids.clean))
    assertResult(GpuBroadcastCleanerListener.Tracking(awaitingCleaning = true, cleaned = 1L))(
      ids.read)
    assert(ids.clean(8L))
    assertResult(GpuBroadcastCleanerListener.Tracking(awaitingCleaning = false, cleaned = 2L))(
      ids.read)
  }

  test("a later start stops the listener that an earlier start attached from forwarding") {
    val cleaner = mock[ContextCleaner]
    val sc = mock[SparkContext]
    when(sc.cleaner).thenReturn(Some(cleaner))
    val earlier = new ArrayBuffer[Long]()
    GpuBroadcastCleanerListener.init(sc, earlier += _)
    try {
      GpuBroadcastCleanerListener.attach()
      val attached = ArgumentCaptor.forClass(classOf[CleanerListener])
      verify(cleaner).attachListener(attached.capture())
      GpuBroadcastCleanerListener.register(7L)
      GpuBroadcastCleanerListener.init(mock[SparkContext], _ => ())
      attached.getValue.broadcastCleaned(7L)
      assert(earlier.isEmpty, "the earlier start's listener forwarded a broadcast")
    } finally {
      GpuBroadcastCleanerListener.shutdown()
    }
  }
}
