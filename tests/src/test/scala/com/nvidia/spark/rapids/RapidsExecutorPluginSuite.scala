/*
 * Copyright (c) 2021-2026, NVIDIA CORPORATION.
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
import org.mockito.Mockito.verifyNoInteractions
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar.mock

import org.apache.spark.SparkEnv
import org.apache.spark.api.plugin.PluginContext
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

    override private[rapids] def shutdownAsyncProfilerIfEnabled(): Unit = {
      calls += "async profiler"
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

  test("cluster executor shutdown flushes both profilers without in-process teardown") {
    val plugin = new RecordingExecutorPlugin
    withSparkEnv(mockSparkEnv("1")) {
      plugin.shutdown()
    }
    assert(plugin.calls.toSeq == Seq("profiler", "async profiler"))
  }

  test("executor shutdown runs in-process teardown in local mode or without a SparkEnv") {
    Seq(mockSparkEnv("driver"), null).foreach { env =>
      val plugin = new RecordingExecutorPlugin
      withSparkEnv(env) {
        plugin.shutdown()
      }
      assert(plugin.calls.toSeq == Seq("teardown"))
    }
  }

  test("cluster executor shutdown and leak checks stay guarded after SparkEnv is cleared") {
    val plugin = new RecordingExecutorPlugin
    val checkLeaks = mock[Runnable]
    withSparkEnv(mockSparkEnv("1")) {
      plugin.init(mock[PluginContext], Collections.emptyMap[String, String]())
      SparkEnv.set(null)
      plugin.shutdown()
      plugin.wrapCheckLeakHook(checkLeaks).run()
    }
    assert(plugin.calls.toSeq == Seq("profiler", "async profiler"))
    verifyNoInteractions(checkLeaks)
  }

  test("the leak check hook reads the live environment when no cluster executor was captured") {
    val plugin = new RecordingExecutorPlugin
    var checks = 0
    val hook = plugin.wrapCheckLeakHook(() => { checks += 1 })
    withSparkEnv(mockSparkEnv("1")) {
      hook.run()
      assert(checks == 0)
    }
    withSparkEnv(mockSparkEnv("driver")) {
      hook.run()
      assert(checks == 1)
    }
    withSparkEnv(null) {
      hook.run()
      assert(checks == 2)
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
