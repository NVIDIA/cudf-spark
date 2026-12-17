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

import java.io.File
import java.nio.file.Files
import java.util.concurrent.{CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.AtomicReference

import scala.io.Source

import com.nvidia.spark.rapids.shims.SparkShimImpl
import org.scalatest.funsuite.AnyFunSuite

class ClassInitializationSuite extends AnyFunSuite with FQSuiteName {
  private val JvmOptionEnvironmentVariables =
    Seq("_JAVA_OPTIONS", "JAVA_TOOL_OPTIONS", "JDK_JAVA_OPTIONS")

  test("SparkShimImpl and GpuOverrides can be initialized concurrently") {
    assume(VersionUtils.isDataBricks ||
        (VersionUtils.isSpark && VersionUtils.cmpSparkVersion(3, 4, 0) >= 0),
      "The affected shimExecs initializers are only in Databricks or Spark 3.4+")

    val result = runChild()
    assert(result.finished, s"Class-initialization reproducer timed out:\n${result.output}")
    assert(result.exitCode === 0,
      s"Class-initialization reproducer failed with exit code ${result.exitCode}:\n" +
        result.output)
  }

  test("class-initialization child does not inherit JVM option environment variables") {
    val processBuilder = new ProcessBuilder("java")
    JvmOptionEnvironmentVariables.foreach { variable =>
      processBuilder.environment().put(variable, "test-options")
    }

    removeInheritedJvmOptions(processBuilder)

    assert(!JvmOptionEnvironmentVariables.exists(processBuilder.environment().containsKey))
  }

  private def runChild(): ChildResult = {
    val java = new File(System.getProperty("java.home"), "bin/java").getAbsolutePath
    val classPath = System.getProperty("java.class.path")
    val mainClass = GpuOverridesClassInitializationReproducer.getClass.getName.stripSuffix("$")
    // Avoid pipe backpressure while waiting and preserve diagnostics after forced termination,
    // which closes the Process streams on some JDKs.
    val outputFile = Files.createTempFile("class-initialization-child-", ".log")
    try {
      val processBuilder = new ProcessBuilder(
        java,
        "-Dcom.nvidia.spark.rapids.runningTests=true",
        "-cp",
        classPath,
        mainClass)

      // Keep the controlled class-loading schedule isolated from agents injected through
      // inherited JVM options.
      removeInheritedJvmOptions(processBuilder)

      val process = processBuilder
        .redirectErrorStream(true)
        .redirectOutput(outputFile.toFile)
        .start()

      val finished = process.waitFor(30, TimeUnit.SECONDS)
      if (!finished) {
        process.destroyForcibly()
        process.waitFor()
      }

      val source = Source.fromFile(outputFile.toFile, "UTF-8")
      val output = try {
        source.mkString
      } finally {
        source.close()
      }

      ChildResult(finished, process.exitValue(), output)
    } finally {
      Files.deleteIfExists(outputFile)
    }
  }

  private def removeInheritedJvmOptions(processBuilder: ProcessBuilder): Unit = {
    JvmOptionEnvironmentVariables.foreach(processBuilder.environment().remove)
  }

  private case class ChildResult(finished: Boolean, exitCode: Int, output: String)
}

/**
 * Runs in a child JVM because JVM class initialization can only happen once. A cooperative hook
 * pauses the GpuOverrides initializer while it retains its class-initialization lock and makes the
 * production lock ordering deterministic:
 *
 *  1. pause GpuOverrides while it owns its class-initialization lock;
 *  2. initialize SparkShimImpl until it waits for GpuOverrides;
 *  3. resume GpuOverrides so it reaches SparkShimImpl.ansiCastRule.
 *
 * With any cyclic dependency between GpuOverrides and SparkShimImpl, both threads remain stuck.
 */
object GpuOverridesClassInitializationReproducer {
  private val SparkShimImplClass = "com.nvidia.spark.rapids.shims.SparkShimImpl$"
  private val WaitForFrameSeconds = 5L
  private val WaitForCompletionSeconds = 5L
  private val WaitForHookSeconds = 10L

  def main(args: Array[String]): Unit = {
    System.exit(runReproducer())
  }

  private def runReproducer(): Int = {
    val overridesAtHook = new CountDownLatch(1)
    val releaseOverrides = new CountDownLatch(1)
    ClassInitializationTestHook.setGpuOverridesInitializerHook(new Runnable {
      override def run(): Unit = {
        overridesAtHook.countDown()
        if (!releaseOverrides.await(WaitForHookSeconds, TimeUnit.SECONDS)) {
          throw new IllegalStateException("Timed out waiting to release GpuOverrides")
        }
      }
    })

    try {
      runReproducer(overridesAtHook, releaseOverrides)
    } finally {
      releaseOverrides.countDown()
      ClassInitializationTestHook.clearGpuOverridesInitializerHook()
    }
  }

  private def runReproducer(
      overridesAtHook: CountDownLatch,
      releaseOverrides: CountDownLatch): Int = {
    // Resolve the classes before starting either initializer. Installing the hook above also
    // initializes its dependency-free holder before GpuOverrides acquires its initialization lock.
    val loader = Thread.currentThread().getContextClassLoader
    Class.forName("com.nvidia.spark.rapids.GpuOverrides$", false, loader)
    Class.forName(SparkShimImplClass, false, loader)

    val overridesFailure = new AtomicReference[Throwable]()
    val overridesThread = daemonThread("initialize-gpu-overrides") {
      try {
        GpuOverrides.getTimeParserPolicy
      } catch {
        case t: Throwable => overridesFailure.set(t)
      }
    }
    overridesThread.start()

    if (!overridesAtHook.await(WaitForHookSeconds, TimeUnit.SECONDS)) {
      printThreads("GpuOverrides did not reach its class-initialization test hook",
        Seq(overridesThread))
      return 3
    }

    val shimsFailure = new AtomicReference[Throwable]()
    val shimsThread = daemonThread("initialize-spark-shims") {
      try {
        // This is the first-touch path from MultiFilePartitionReaderFactoryBase. A null partition
        // is sufficient because SparkShimImpl must initialize before dispatching the method; after
        // successful initialization the expected NPE is ignored.
        SparkShimImpl.getPartitionFiles(null)
      } catch {
        case _: NullPointerException =>
        case t: Throwable => shimsFailure.set(t)
      }
    }
    shimsThread.start()

    val shimInitializationStarted = waitForFrame(shimsThread, SparkShimImplClass)
    if (!shimInitializationStarted && shimsThread.isAlive) {
      printThreads("SparkShimImpl did not reach its shim initializer", Seq(shimsThread))
      return 4
    }

    // SparkShimImpl has either entered its initializer or completed. Let GpuOverrides continue to
    // expose any cyclic class-initialization dependency.
    releaseOverrides.countDown()

    val completionDeadline =
      System.nanoTime() + TimeUnit.SECONDS.toNanos(WaitForCompletionSeconds)
    joinUntil(overridesThread, completionDeadline)
    joinUntil(shimsThread, completionDeadline)

    if (overridesThread.isAlive && shimsThread.isAlive &&
        hasFrame(overridesThread, "com.nvidia.spark.rapids.GpuOverrides$") &&
        hasFrame(shimsThread, SparkShimImplClass)) {
      printThreads("Reproduced SparkShimImpl/GpuOverrides class-initialization deadlock",
        Seq(overridesThread, shimsThread))
      return 2
    }

    if (overridesThread.isAlive || shimsThread.isAlive) {
      printThreads("Class initializers did not complete", Seq(overridesThread, shimsThread))
      return 5
    }

    val failures = Seq(overridesFailure.get(), shimsFailure.get()).filter(_ != null)
    if (failures.nonEmpty) {
      failures.foreach(_.printStackTrace(System.out))
      return 6
    }

    0
  }

  private def daemonThread(name: String)(body: => Unit): Thread = {
    val thread = new Thread(new Runnable {
      override def run(): Unit = body
    }, name)
    thread.setDaemon(true)
    thread
  }

  private def waitForFrame(thread: Thread, classNamePrefix: String): Boolean = {
    val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(WaitForFrameSeconds)
    while (thread.isAlive && System.nanoTime() < deadline) {
      if (hasFrame(thread, classNamePrefix)) {
        return true
      }
      Thread.sleep(1)
    }
    false
  }

  private def joinUntil(thread: Thread, deadlineNanos: Long): Unit = {
    val remainingNanos = deadlineNanos - System.nanoTime()
    if (thread.isAlive && remainingNanos > 0) {
      thread.join(math.max(1L, TimeUnit.NANOSECONDS.toMillis(remainingNanos)))
    }
  }

  private def hasFrame(thread: Thread, classNamePrefix: String): Boolean = {
    thread.getStackTrace.exists(_.getClassName.startsWith(classNamePrefix))
  }

  private def printThreads(message: String, threads: Seq[Thread]): Unit = {
    ConsoleOutput.writeErrorLine(message)
    threads.foreach { thread =>
      ConsoleOutput.writeErrorLine("\"" + thread.getName + "\" state=" + thread.getState)
      thread.getStackTrace.foreach(frame => ConsoleOutput.writeErrorLine(s"\tat $frame"))
    }
  }
}
