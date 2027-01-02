/*
 * Copyright (c) 2021-2027, NVIDIA CORPORATION.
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

import java.util.Collections

import scala.collection.mutable.ArrayBuffer

import com.nvidia.spark.rapids.TestUtils.{mockSparkEnv, withSparkEnv}
import org.mockito.Mockito.{times, verify, verifyNoInteractions}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar.mock

import org.apache.spark.SparkEnv
import org.apache.spark.api.plugin.{ExecutorPlugin, PluginContext}
import org.apache.spark.sql.rapids.execution.TrampolineUtil

class RapidsExecutorPluginSuite extends AnyFunSuite {
  /** Records which shutdown paths run instead of touching real profilers or GPU state. */
  private class RecordingExecutorPlugin extends RapidsExecutorPlugin {
    val calls = new ArrayBuffer[String]()

    override private[rapids] def initializeExecutor(
        pluginContext: PluginContext,
        extraConf: java.util.Map[String, String]): Unit = ()

    override private[rapids] def shutdownInProcess(): Unit = {
      calls += "teardown"
    }

    override private[rapids] def shutdownProfiler(): Unit = {
      calls += "profiler"
    }

    override private[rapids] def shutdownAsyncProfiler(): Unit = {
      calls += "async profiler"
    }
  }

  private class RecordingExtensionPlugin extends ExecutorPlugin {
    var shutdowns = 0

    override def init(
        pluginContext: PluginContext,
        extraConf: java.util.Map[String, String]): Unit = ()

    override def shutdown(): Unit = {
      shutdowns += 1
    }
  }

  test("only non-empty, non-driver executor IDs identify cluster executors") {
    assert(!TrampolineUtil.isClusterExecutor(null))
    Seq((null, false), ("", false), ("driver", false), ("0", true), ("1", true))
      .foreach { case (id, expected) =>
        withClue(s"executor ID $id: ") {
          assert(TrampolineUtil.isClusterExecutor(mockSparkEnv(id)) == expected)
        }
      }
  }

  test("cluster executor shutdown flushes profiler and only enabled async profiler") {
    try {
      Seq(true -> Seq("profiler", "async profiler"), false -> Seq("profiler")).foreach {
        case (asyncEnabled, expected) =>
          val plugin = new RecordingExecutorPlugin
          plugin.setAsyncProfilerEnabled(asyncEnabled)
          withSparkEnv(mockSparkEnv("1")) {
            plugin.init(mock[PluginContext], Collections.emptyMap[String, String]())
            SparkEnv.set(null)
            plugin.shutdown()
          }
          assert(plugin.calls.toSeq == expected)
      }
    } finally {
      GpuCpuBridgeThreadPool.setClusterExecutor(false)
    }
  }

  test("cluster executor shutdown closes shuffle endpoints and notifies extra plugins") {
    try {
      val extension = new RecordingExtensionPlugin
      val cleanupEndpoint = mock[ShuffleCleanupEndpoint]
      val ucxEndpoint = mock[ShuffleCleanupEndpoint]
      val heartbeatEndpoint = mock[RapidsShuffleHeartbeatEndpoint]
      val plugin = new RecordingExecutorPlugin {
        override private[rapids] lazy val extraExecutorPlugins: Seq[ExecutorPlugin] =
          Seq(extension)
      }
      plugin.shuffleCleanupEndpoint = cleanupEndpoint
      plugin.ucxReclaimEndpoint = ucxEndpoint
      plugin.rapidsShuffleHeartbeatEndpoint = heartbeatEndpoint
      withSparkEnv(mockSparkEnv("1")) {
        plugin.init(mock[PluginContext], Collections.emptyMap[String, String]())
        SparkEnv.set(null)
        plugin.shutdown()
      }
      verify(cleanupEndpoint, times(1)).closeWithoutCleanup()
      verify(ucxEndpoint, times(1)).closeWithoutCleanup()
      verify(heartbeatEndpoint, times(1)).close()
      assert(extension.shutdowns == 1)
      assert(plugin.calls.toSeq == Seq("profiler"))
    } finally {
      GpuCpuBridgeThreadPool.setClusterExecutor(false)
    }
  }

  test("executor shutdown runs in-process teardown in local mode or without a SparkEnv") {
    try {
      Seq(mockSparkEnv("driver"), null).foreach { env =>
        val plugin = new RecordingExecutorPlugin
        withSparkEnv(env) {
          plugin.init(mock[PluginContext], Collections.emptyMap[String, String]())
          plugin.shutdown()
        }
        assert(plugin.calls.toSeq == Seq("teardown"))
      }
    } finally {
      GpuCpuBridgeThreadPool.setClusterExecutor(false)
    }
  }

  test("cluster executor shutdown and leak checks stay guarded after SparkEnv is cleared") {
    try {
      val plugin = new RecordingExecutorPlugin
      val checkLeaks = mock[Runnable]
      withSparkEnv(mockSparkEnv("1")) {
        plugin.init(mock[PluginContext], Collections.emptyMap[String, String]())
        SparkEnv.set(null)
        plugin.shutdown()
        plugin.wrapCheckLeakHook(checkLeaks).run()
      }
      assert(plugin.calls.toSeq == Seq("profiler"))
      verifyNoInteractions(checkLeaks)
    } finally {
      GpuCpuBridgeThreadPool.setClusterExecutor(false)
    }
  }

  test("the leak check hook uses the captured role rather than the live environment") {
    try {
      val plugin = new RecordingExecutorPlugin
      var checks = 0
      val hook = plugin.wrapCheckLeakHook(() => { checks += 1 })
      withSparkEnv(mockSparkEnv("1")) {
        hook.run()
        assert(checks == 1)
      }
      withSparkEnv(null) {
        hook.run()
        assert(checks == 2)
      }

      val clusterPlugin = new RecordingExecutorPlugin
      withSparkEnv(mockSparkEnv("1")) {
        clusterPlugin.init(mock[PluginContext], Collections.emptyMap[String, String]())
      }
      var clusterChecks = 0
      val clusterHook = clusterPlugin.wrapCheckLeakHook(() => { clusterChecks += 1 })
      withSparkEnv(mockSparkEnv("driver")) {
        clusterHook.run()
        assert(clusterChecks == 0)
      }
      withSparkEnv(null) {
        clusterHook.run()
        assert(clusterChecks == 0)
      }
    } finally {
      GpuCpuBridgeThreadPool.setClusterExecutor(false)
    }
  }

  test("fatal CUDA exit runs after an interrupted GPU core dump wait") {
    var exited = false
    try {
      RapidsExecutorPlugin.waitForGpuCoreDumpThenExit(
        throw new InterruptedException("injected wait interruption"),
        { exited = true })
      assert(exited)
      assert(Thread.currentThread().isInterrupted)
    } finally {
      Thread.interrupted()
    }
  }

  test("fatal CUDA exit waits for GPU core dump despite a pending interrupt") {
    var waitInterrupted = true
    var exitInterrupted = true
    try {
      Thread.currentThread().interrupt()
      RapidsExecutorPlugin.waitForGpuCoreDumpThenExit(
        { waitInterrupted = Thread.currentThread().isInterrupted },
        { exitInterrupted = Thread.currentThread().isInterrupted })
      assert(!waitInterrupted)
      assert(!exitInterrupted)
      assert(Thread.currentThread().isInterrupted)
    } finally {
      Thread.interrupted()
    }
  }

  test("fatal CUDA exit runs after a failed GPU core dump wait") {
    var exited = false
    RapidsExecutorPlugin.waitForGpuCoreDumpThenExit(
      throw new IllegalStateException("injected wait failure"),
      { exited = true })
    assert(exited)
  }

  test("cudf version check") {
    assert(RapidsExecutorPlugin.cudfVersionSatisfied("7", "7"))
    assert(!RapidsExecutorPlugin.cudfVersionSatisfied("7", "8"))
    assert(RapidsExecutorPlugin.cudfVersionSatisfied("7", "7.2"))
    assert(!RapidsExecutorPlugin.cudfVersionSatisfied("7", "8.7"))
    assert(RapidsExecutorPlugin.cudfVersionSatisfied("7", "7.2.1"))
    assert(RapidsExecutorPlugin.cudfVersionSatisfied("7.0", "7.0"))
    assert(RapidsExecutorPlugin.cudfVersionSatisfied("7.0", "7.0.1"))
    assert(RapidsExecutorPlugin.cudfVersionSatisfied("7.0", "7.0.1.3"))
    assert(!RapidsExecutorPlugin.cudfVersionSatisfied("7.0", "7"))
    assert(!RapidsExecutorPlugin.cudfVersionSatisfied("7.0", "7.1"))
    assert(RapidsExecutorPlugin.cudfVersionSatisfied("7.0.1", "7.0.1"))
    assert(RapidsExecutorPlugin.cudfVersionSatisfied("7.0.1", "7.0.1.3"))
    assert(RapidsExecutorPlugin.cudfVersionSatisfied("7.0.1", "7.0.2"))
    assert(RapidsExecutorPlugin.cudfVersionSatisfied("7.0.1", "7.0.2.3"))
    assert(!RapidsExecutorPlugin.cudfVersionSatisfied("7.0.1", "7"))
    assert(!RapidsExecutorPlugin.cudfVersionSatisfied("7.0.1", "7.0"))
    assert(!RapidsExecutorPlugin.cudfVersionSatisfied("7.0.1", "7.0.0"))
    assert(!RapidsExecutorPlugin.cudfVersionSatisfied("7.0.1", "7.1"))
    assert(!RapidsExecutorPlugin.cudfVersionSatisfied("7.0.1", "7.1.1"))
    assert(!RapidsExecutorPlugin.cudfVersionSatisfied("7.0.1", "7.0.1-special"))
    assert(!RapidsExecutorPlugin.cudfVersionSatisfied("7.0.1-special", "7.0.1"))
    assert(RapidsExecutorPlugin.cudfVersionSatisfied("7.0.1-special", "7.0.1-special"))
    assert(!RapidsExecutorPlugin.cudfVersionSatisfied("7.0.2-special", "7.0.1-special"))
    assert(RapidsExecutorPlugin.cudfVersionSatisfied("7.0.1-special", "7.0.2-special"))
    assert(!RapidsExecutorPlugin.cudfVersionSatisfied("7.0.2.2.2", "7.0.2.2"))
    assert(RapidsExecutorPlugin.cudfVersionSatisfied("7.0.2.2.2", "7.0.2.2.2"))
    assert(RapidsExecutorPlugin.cudfVersionSatisfied("7.0.1-20220101.001122-12", "7.0.1-SNAPSHOT"))
    assert(!RapidsExecutorPlugin.cudfVersionSatisfied("7.0.1-SNAPSHOT", "7.0.1-20220101.001122-12"))
  }

  test("safeShutdown runs all steps when none fail") {
    var count = 0
    RapidsPluginUtils.safeShutdown(Seq(
      () => count += 1,
      () => count += 1))
    assert(count === 2)
  }

  test("safeShutdown runs remaining steps after a failure") {
    var count = 0
    val ex = intercept[RuntimeException] {
      RapidsPluginUtils.safeShutdown(Seq(
        () => count += 1,
        () => throw new RuntimeException("first"),
        () => count += 1,
        () => throw new IllegalStateException("second")))
    }
    assert(count === 2)
    assert(ex.getMessage === "first")
    assert(ex.getSuppressed.length === 1)
    assert(ex.getSuppressed()(0).isInstanceOf[IllegalStateException])
    assert(ex.getSuppressed()(0).getMessage === "second")
  }

  test("safeShutdown rethrows the only failure") {
    val ex = intercept[RuntimeException] {
      RapidsPluginUtils.safeShutdown(Seq(() => throw new RuntimeException("only")))
    }
    assert(ex.getMessage === "only")
    assert(ex.getSuppressed.isEmpty)
  }
}
