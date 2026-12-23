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

import com.nvidia.spark.rapids.QueryEndReclaimPolicy.Part
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar.mock

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.sql.rapids.{DriverGcTrigger, GpuBroadcastCleanerListener, GpuShuffleEnv,
  GpuShuffleRegistry}

/**
 * The check that both plugins run before they start the UCX shuffle reclaim. Each test changes
 * one input of a setup the check admits. The check is a pure function of its inputs, so the
 * suite needs no SparkContext, shuffle manager or GPU, and the tests of the driver's start give
 * it mock contexts.
 */
class UcxReclaimAdmissionSuite extends AnyFunSuite {
  // Inputs use legacy names to cover alias resolution; reasons name the canonical keys.
  private val gateKey = "spark.rapids.memory.cleanup.queryEnd"
  private val modeKey = "spark.rapids.shuffle.mode"
  private val managerKey = "spark.shuffle.manager"

  private val base = new SparkConf(false)
    .set(managerKey, GpuShuffleEnv.RAPIDS_SHUFFLE_CLASS)
    .set(modeKey, "UCX")
    .set(gateKey, "shuffle")

  private def refusal(
      conf: SparkConf,
      isDataBricks: Boolean,
      part: Part.Value = Part.Shuffle): Option[String] = {
    val rapidsConf = new RapidsConf(conf)
    UcxShuffleReclaim.refusal(part, rapidsConf.queryEndReclaimPolicy, rapidsConf, conf,
      isDataBricks)
  }

  private def assertRefusalNames(refused: Option[String], names: String*): Unit = {
    assert(refused.isDefined, "the setup was admitted")
    names.foreach { name =>
      assert(refused.exists(_.contains(name)), s"the reason does not name $name: $refused")
    }
  }

  test("a UCX setup with the gate on and the RAPIDS shuffle manager is admitted") {
    assertResult(None)(refusal(base.clone, isDataBricks = false))
  }

  test("an unset gate key refuses, with a reason that names the key") {
    assertRefusalNames(refusal(base.clone.remove(gateKey), isDataBricks = false),
      RapidsConf.RECLAIM_ON_QUERY_END.key)
  }

  test("the policy key parses an empty list, shuffle and broadcast, and rejects an unknown name") {
    val policyKey = RapidsConf.RECLAIM_ON_QUERY_END.key
    def parts(value: String): Set[Part.Value] =
      new RapidsConf(new SparkConf(false).set(policyKey, value)).queryEndReclaimPolicy.parts
    assertResult(Set.empty)(parts(""))
    assertResult(Set(Part.Shuffle))(parts(" shuffle "))
    assertResult(Set(Part.Shuffle, Part.Broadcast))(parts("shuffle, broadcast"))
    val e = intercept[IllegalArgumentException](parts("shuffle,nope"))
    assert(e.getMessage.contains(policyKey) && e.getMessage.contains("nope"), e.getMessage)
  }

  test("an empty policy admits no poll, and broadcast alone admits the poll and refuses the " +
      "shuffle reclaim") {
    val conf = base.clone.remove(gateKey)
    val rapidsConf = new RapidsConf(conf)
    def pollAdmitted(policy: QueryEndReclaimPolicy): Boolean =
      UcxShuffleReclaim.pollAdmitted(policy, rapidsConf, conf, isDataBricks = false)
    val broadcastAlone = QueryEndReclaimPolicy(Set(Part.Broadcast))
    assert(!pollAdmitted(rapidsConf.queryEndReclaimPolicy))
    assert(pollAdmitted(broadcastAlone))
    assertRefusalNames(UcxShuffleReclaim.refusal(Part.Shuffle, broadcastAlone, rapidsConf, conf,
      isDataBricks = false), RapidsConf.RECLAIM_ON_QUERY_END.key)
  }

  test("broadcast needs Spark's cleaner to track references and to block, and shuffle does not") {
    val both = base.clone.set(gateKey, "shuffle,broadcast")
    assertResult(None)(refusal(both, isDataBricks = false, Part.Broadcast))
    Seq("spark.cleaner.referenceTracking", "spark.cleaner.referenceTracking.blocking").foreach {
      key =>
        val off = both.clone.set(key, "false")
        assertRefusalNames(refusal(off, isDataBricks = false, Part.Broadcast), s"$key is false")
        assertResult(None)(refusal(off, isDataBricks = false))
    }
  }

  test("MULTITHREADED mode refuses, with a reason that names MULTITHREADED") {
    assertRefusalNames(refusal(base.clone.set(modeKey, "MULTITHREADED"), isDataBricks = false),
      "MULTITHREADED")
  }

  test("an unset or non-RAPIDS shuffle manager refuses, with a reason that names " +
      "spark.shuffle.manager") {
    assertRefusalNames(refusal(base.clone.remove(managerKey), isDataBricks = false),
      managerKey)
    assertRefusalNames(refusal(base.clone.set(managerKey, "sort"), isDataBricks = false),
      managerKey)
  }

  test("a Databricks shim refuses, with a reason that names Databricks") {
    assertRefusalNames(refusal(base.clone, isDataBricks = true), "Databricks")
  }

  test("the old fetch protocol does not refuse") {
    val oldProtocol = base.clone.set("spark.shuffle.useOldFetchProtocol", "true")
    assertResult(None)(refusal(oldProtocol, isDataBricks = false))
  }

  test("spark.rapids.shuffle.enabled set to false does not refuse, since the check reads no " +
      "runtime key") {
    val shuffleOff = base.clone.set("spark.rapids.shuffle.enabled", "false")
    assertResult(None)(refusal(shuffleOff, isDataBricks = false))
  }

  test("explainOnly mode refuses, with a reason that names the SQL mode key") {
    // no GPU is set up in this mode, so the endpoint's poll thread could not start
    val explainOnly = base.clone.set("spark.rapids.sql.mode", "explainOnly")
    assertRefusalNames(refusal(explainOnly, isDataBricks = false), RapidsConf.SQL_MODE.key)
  }

  /** Stops what the driver plugin's shutdown stops of the reclaim, each whatever the others do. */
  private def stopDriverReclaim(): Unit =
    Seq[AutoCloseable](() => DriverGcTrigger.shutdown(),
      () => GpuBroadcastCleanerListener.shutdown(),
      () => ShuffleCleanupManager.shutdown(),
      () => GpuShuffleRegistry.shutdown()).safeClose()

  test("a driver GC delay that the key rejects fails the driver's start before it starts " +
      "anything") {
    val badDelay = base.clone.set(gateKey, "broadcast").set(gateKey + ".driverGcDelay", "-1")
    try {
      intercept[IllegalArgumentException] {
        UcxShuffleReclaimDriver.start(mock[SparkContext], new RapidsConf(badDelay), badDelay)
      }
      assert(ShuffleCleanupManager.get == null, "the failed start left a cleanup manager running")
    } finally {
      stopDriverReclaim()
    }
  }

  test("a driver start shuts down the reclaim that another context started, with the policy " +
      "empty too, since Spark never shuts down a context whose plugin init failed") {
    val bothOn = base.clone.set(gateKey, "shuffle,broadcast")
    val off = base.clone.remove(gateKey)
    try {
      UcxShuffleReclaimDriver.start(mock[SparkContext], new RapidsConf(bothOn), bothOn)
      assert(ShuffleCleanupManager.get != null, "the first start started no cleanup manager")
      assert(GpuShuffleRegistry.get != null, "the shuffle part installed no registry")
      UcxShuffleReclaimDriver.start(mock[SparkContext], new RapidsConf(off), off)
      assert(ShuffleCleanupManager.get == null, "the other context's cleanup manager still runs")
      assert(GpuShuffleRegistry.get == null, "the other context's shuffle registry remains")
    } finally {
      stopDriverReclaim()
    }
  }
}
