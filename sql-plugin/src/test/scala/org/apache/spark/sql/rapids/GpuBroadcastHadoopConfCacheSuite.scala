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

import java.util.concurrent.{Callable, Executors, TimeUnit}

import org.apache.hadoop.conf.Configuration
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.{SparkConf, SparkContext}

class GpuBroadcastHadoopConfCacheSuite extends AnyFunSuite {

  private def newSparkContext(name: String): SparkContext = {
    val conf = new SparkConf(false)
      .setMaster("local[1]")
      .setAppName(name)
      .set("spark.ui.enabled", "false")
      .set("spark.driver.host", "127.0.0.1")
      .set("spark.driver.bindAddress", "127.0.0.1")
    new SparkContext(conf)
  }

  private def withSparkContext(body: SparkContext => Unit): Unit = {
    val sc = newSparkContext("GpuBroadcastHadoopConfCacheSuite")
    try {
      body(sc)
    } finally {
      sc.stop()
    }
  }

  private def makeConf(pairs: (String, String)*): Configuration = {
    val conf = new Configuration(false)
    pairs.foreach { case (k, v) => conf.set(k, v) }
    conf
  }

  test("reuses broadcast for identical configurations and isolates caller mutations") {
    withSparkContext { sc =>
      val c1 = makeConf("k1" -> "v1", "k2" -> "v2")
      val c2 = makeConf("k2" -> "v2", "k1" -> "v1")

      val bc1 = GpuBroadcastHadoopConfCache.getOrCreate(sc, c1)
      val bc2 = GpuBroadcastHadoopConfCache.getOrCreate(sc, c2)
      assert(bc1.id == bc2.id)

      // Mutating caller's Configuration must not affect cached broadcast value
      c1.set("k1", "mutated")
      assert(bc1.value.value.get("k1") == "v1")

      val bc3 = GpuBroadcastHadoopConfCache.getOrCreate(sc, c1)
      assert(bc3.id != bc1.id)
      assert(bc3.value.value.get("k1") == "mutated")

      // Subset, superset, and same-size different-key configs must not false-hit
      val bcSub = GpuBroadcastHadoopConfCache.getOrCreate(sc, makeConf("k1" -> "v1"))
      val bcSup = GpuBroadcastHadoopConfCache.getOrCreate(
        sc, makeConf("k1" -> "v1", "k2" -> "v2", "k3" -> "v3"))
      val bcDiffKey = GpuBroadcastHadoopConfCache.getOrCreate(
        sc, makeConf("k1" -> "v1", "k9" -> "v2"))
      assert(Set(bc1.id, bc3.id, bcSub.id, bcSup.id, bcDiffKey.id).size == 5)
    }
  }

  test("supports LRU fallback hits and bounded eviction") {
    withSparkContext { sc =>
      val configs = (0 until 9).map(i => makeConf("id" -> i.toString))
      val firstIds = configs.take(8).map(c => GpuBroadcastHadoopConfCache.getOrCreate(sc, c).id)
      assert(firstIds.distinct.size == 8)

      // Touch entry 0 via LRU fallback (MRU is currently entry 7), promoting entry 0 to MRU.
      val hit0 = GpuBroadcastHadoopConfCache.getOrCreate(sc, makeConf("id" -> "0"))
      assert(hit0.id == firstIds(0))

      // Inserting a 9th distinct config evicts the LRU entry (entry 1), not promoted entry 0.
      val bc8 = GpuBroadcastHadoopConfCache.getOrCreate(sc, configs(8))
      assert(!firstIds.contains(bc8.id))

      val stillCached0 = GpuBroadcastHadoopConfCache.getOrCreate(sc, makeConf("id" -> "0"))
      assert(stillCached0.id == firstIds(0))

      val recreated1 = GpuBroadcastHadoopConfCache.getOrCreate(sc, makeConf("id" -> "1"))
      assert(recreated1.id != firstIds(1))
    }
  }

  test("replaces destroyed cached broadcasts on both MRU and LRU paths") {
    withSparkContext { sc =>
      val c1 = makeConf("k" -> "v1")
      val c2 = makeConf("k" -> "v2")

      val bc1 = GpuBroadcastHadoopConfCache.getOrCreate(sc, c1)
      bc1.destroy()
      assert(!bc1.isValid)

      // MRU path detects destroyed broadcast and recreates a valid one
      val bc1New = GpuBroadcastHadoopConfCache.getOrCreate(sc, c1)
      assert(bc1New.id != bc1.id)
      assert(bc1New.isValid)
      assert(bc1New.value.value.get("k") == "v1")

      // Move bc1New behind c2 in LRU, destroy bc1New, then look up c1 via LRU path
      val bc2 = GpuBroadcastHadoopConfCache.getOrCreate(sc, c2)
      assert(bc2.id != bc1New.id)
      bc1New.destroy()
      assert(!bc1New.isValid)

      val bc1LruNew = GpuBroadcastHadoopConfCache.getOrCreate(sc, c1)
      assert(bc1LruNew.id != bc1New.id)
      assert(bc1LruNew.isValid)
      assert(bc1LruNew.value.value.get("k") == "v1")
    }
  }

  test("handles null arguments, stopped SparkContext, and SparkContext switches") {
    val sc1 = newSparkContext("GpuBroadcastHadoopConfCacheSuite-1")
    val conf = makeConf("k" -> "v")
    val bcSc1 = try {
      intercept[NullPointerException] {
        GpuBroadcastHadoopConfCache.getOrCreate(null, conf)
      }
      intercept[NullPointerException] {
        GpuBroadcastHadoopConfCache.getOrCreate(sc1, null)
      }
      GpuBroadcastHadoopConfCache.getOrCreate(sc1, conf)
    } finally {
      sc1.stop()
    }

    // Stopped SparkContext delegates to sc.broadcast which throws IllegalStateException
    intercept[IllegalStateException] {
      GpuBroadcastHadoopConfCache.getOrCreate(sc1, conf)
    }

    val sc2 = newSparkContext("GpuBroadcastHadoopConfCacheSuite-2")
    try {
      val bcSc2 = GpuBroadcastHadoopConfCache.getOrCreate(sc2, conf)
      assert(bcSc2.isValid)
      assert(bcSc2.value.value.get("k") == "v")
      assert(bcSc2 ne bcSc1)

      // Calling with an unrelated stopped SparkContext must not wipe live sc2's cache
      intercept[IllegalStateException] {
        GpuBroadcastHadoopConfCache.getOrCreate(sc1, conf)
      }
      val bcSc2Again = GpuBroadcastHadoopConfCache.getOrCreate(sc2, conf)
      assert(bcSc2Again.id == bcSc2.id)
    } finally {
      sc2.stop()
    }
  }

  test("supports concurrent getOrCreate calls safely") {
    withSparkContext { sc =>
      val pool = Executors.newFixedThreadPool(4)
      try {
        val tasks = (0 until 16).map { i =>
          new Callable[(Int, Long, String)] {
            override def call(): (Int, Long, String) = {
              val group = i % 2
              val bc = GpuBroadcastHadoopConfCache.getOrCreate(sc, makeConf("g" -> group.toString))
              (group, bc.id, bc.value.value.get("g"))
            }
          }
        }
        val results = tasks.map(t => pool.submit(t)).map(_.get(30, TimeUnit.SECONDS))
        results.foreach { case (group, _, v) => assert(v == group.toString) }
        val idsByGroup = results.groupBy(_._1).map { case (g, rs) => g -> rs.map(_._2).distinct }
        assert(idsByGroup(0).size == 1)
        assert(idsByGroup(1).size == 1)
        assert(idsByGroup(0).head != idsByGroup(1).head)
      } finally {
        pool.shutdownNow()
      }
    }
  }
}
