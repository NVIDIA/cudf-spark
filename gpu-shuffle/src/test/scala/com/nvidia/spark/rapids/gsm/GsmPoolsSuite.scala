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

import java.util.concurrent.{ConcurrentHashMap, CountDownLatch, TimeUnit}

import scala.collection.JavaConverters._

import org.scalatest.funsuite.AnyFunSuite

class GsmPoolsSuite extends AnyFunSuite {

  test("newThread returns an unstarted daemon thread with the name that runs the body") {
    val ran = new CountDownLatch(1)
    val t = GsmPools.newThread("gsm-test", () => ran.countDown())
    assert(t.getName === "gsm-test")
    assert(t.isDaemon)
    assert(t.getState === Thread.State.NEW)
    t.start()
    assert(ran.await(30, TimeUnit.SECONDS))
    t.join(30000)
    assert(!t.isAlive)
  }

  test("newFixed runs tasks on N daemon threads named name-1..N") {
    val threads = 3
    val pool = GsmPools.newFixed(threads, "gsm-pool")
    try {
      assert(pool.getCorePoolSize === threads)
      assert(pool.getMaximumPoolSize === threads)
      val seen = ConcurrentHashMap.newKeySet[(String, Boolean)]()
      // Every task waits until all have started, so each runs on its own thread.
      val started = new CountDownLatch(threads)
      val done = new CountDownLatch(threads)
      (1 to threads).foreach { _ =>
        pool.execute(() => {
          val t = Thread.currentThread()
          seen.add((t.getName, t.isDaemon))
          started.countDown()
          started.await(30, TimeUnit.SECONDS)
          done.countDown()
        })
      }
      assert(done.await(30, TimeUnit.SECONDS))
      assert(seen.asScala.toSet === (1 to threads).map(i => (s"gsm-pool-$i", true)).toSet)
    } finally {
      pool.shutdown()
      assert(pool.awaitTermination(30, TimeUnit.SECONDS))
    }
  }

  test("newFixed queues tasks beyond its thread count") {
    val pool = GsmPools.newFixed(1, "gsm-one")
    try {
      val done = new CountDownLatch(5)
      (1 to 5).foreach(_ => pool.execute(() => done.countDown()))
      assert(done.await(30, TimeUnit.SECONDS))
      assert(pool.getLargestPoolSize === 1)
    } finally {
      pool.shutdown()
      assert(pool.awaitTermination(30, TimeUnit.SECONDS))
    }
  }
}
