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

import java.io.{
  BufferedWriter, ByteArrayInputStream, ByteArrayOutputStream, InputStream, OutputStream, Writer}
import java.lang.management.ManagementFactory
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path, Paths}
import java.util.concurrent.{ConcurrentLinkedQueue, CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.AtomicLong

import org.apache.hadoop.fs.FileUtil
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext

class ParallelUnitTestRunnerSuite extends AnyFunSuite {
  private val fixtureSuiteName = classOf[ParallelUnitTestRunnerExpectedFailureFixtureSuite].getName
  private val gib = 1024L * 1024 * 1024

  private def runFixture(args: Array[String], freeGpuMemory: Long = 24L * gib): Unit = {
    ParallelUnitTestRunner.run(args, () => (freeGpuMemory, 24L * gib))
  }

  private def verifyExpectedChildJvmFailure(body: => Unit): Unit = {
    info("[parallel-unit-test-runner self-test] BEGIN expected child JVM failure")
    val error = intercept[IllegalStateException] {
      body
    }
    assert(error.getMessage.contains(fixtureSuiteName))
    info(
      "[parallel-unit-test-runner self-test] END expected child JVM failure was propagated")
  }

  private def fixtureRunnerArgs(
      reportsDir: Path,
      failFixture: Boolean,
      spoofResult: Boolean = false,
      sparkConfs: String = "",
      wildcardSuites: String = fixtureSuiteName,
      extraJvmArgs: Seq[String] = Seq.empty): Array[String] = {
    val testClasses = Paths.get(getClass.getProtectionDomain.getCodeSource.getLocation.toURI)
    val fixtureJvmArgs = (Seq(
      if (failFixture) {
        Some(s"-D${ParallelUnitTestRunnerExpectedFailureFixtureSuite.FAIL_PROPERTY}=true")
      } else {
        None
      },
      if (spoofResult) {
        Some(s"-D${ParallelUnitTestRunnerExpectedFailureFixtureSuite.SPOOF_RESULT_PROPERTY}=true")
      } else {
        None
      })
        .flatten ++ extraJvmArgs)
        .mkString(" ")
    val expectedFailureOutputPrefix =
      if (failFixture) "Expected error, please ignore: " else ""
    Array(
      s"testClasses=$testClasses",
      s"reportsDir=$reportsDir",
      "forkCount=2",
      s"wildcardSuites=$wildcardSuites",
      "tagsToInclude=",
      "tagsToExclude=",
      "suffixes=",
      "testsFilter=",
      "argLine=",
      s"testJvmArgs=$fixtureJvmArgs",
      "shuffleManagerOverride=true",
      "allocationFraction=1.0",
      "maxAllocationFraction=1.0",
      "minAllocationFraction=0.25",
      "testFailureIgnore=false",
      s"expectedFailureOutputPrefix=$expectedFailureOutputPrefix",
      s"sparkConfs=$sparkConfs",
      "suiteTimeoutSeconds=30")
  }

  test("DPP suites are submitted as a serial worker batch") {
    val parquetSuite = "com.nvidia.spark.rapids.ParquetWriterSuite"
    val dppOff =
      "org.apache.spark.sql.rapids.suites.RapidsDynamicPartitionPruningV1SuiteAEOff"
    val dppOn =
      "org.apache.spark.sql.rapids.suites.RapidsDynamicPartitionPruningV1SuiteAEOn"
    val tasks = Seq(
      ParallelUnitTestRunner.SuiteTask(1, "example.SuiteOne"),
      ParallelUnitTestRunner.SuiteTask(2, dppOn),
      ParallelUnitTestRunner.SuiteTask(3, parquetSuite),
      ParallelUnitTestRunner.SuiteTask(4, dppOff),
      ParallelUnitTestRunner.SuiteTask(5, "example.SuiteTwo"))

    val batches = ParallelUnitTestRunner.createSuiteBatches(tasks)

    assert(batches.map(_.tasks.map(_.suite)) === Seq(
      Seq(dppOff, dppOn),
      Seq("example.SuiteOne"),
      Seq(parquetSuite),
      Seq("example.SuiteTwo")))
  }

  test("worker count is capped by suite batches") {
    val tasks = Seq(
      ParallelUnitTestRunner.SuiteTask(
        1,
        "org.apache.spark.sql.rapids.suites.RapidsDynamicPartitionPruningV1SuiteAEOff"),
      ParallelUnitTestRunner.SuiteTask(
        2,
        "org.apache.spark.sql.rapids.suites.RapidsDynamicPartitionPruningV1SuiteAEOn"))
    val batches = ParallelUnitTestRunner.createSuiteBatches(tasks)

    assert(batches.size === 1)
    val workerCount = ParallelUnitTestRunner.effectiveWorkerCount(4, batches, 24L * gib)
    assert(workerCount === 1)
    val (allocation, maximum, minimum) =
      ParallelUnitTestRunner.perWorkerGpuAllocations(workerCount, 1.0, 1.0, 0.25)
    assert(allocation === 0.8)
    assert(maximum === 0.8)
    assert(minimum === 0.25)
  }

  test("GPU allocation fractions are divided across workers") {
    val (allocation, maximum, minimum) =
      ParallelUnitTestRunner.perWorkerGpuAllocations(4, 1.0, 1.0, 0.25)

    assert(math.abs(allocation - 0.2) < 1e-10)
    assert(math.abs(maximum - 0.2) < 1e-10)
    assert(minimum === 0.0625)
  }

  test("worker count budgets 4 GiB per worker with 1 GiB reserve and a maximum of four") {
    val batches = (1 to 8).map { id =>
      ParallelUnitTestRunner.SuiteBatch(Seq(
        ParallelUnitTestRunner.SuiteTask(id, s"example.Suite$id")))
    }
    Seq(80L -> 4, 17L -> 4, 16L -> 3, 13L -> 3, 9L -> 2, 5L -> 1).foreach {
      case (freeGiB, expectedWorkers) =>
        assert(ParallelUnitTestRunner.effectiveWorkerCount(8, batches, freeGiB * gib) ===
            expectedWorkers)
    }
    assert(ParallelUnitTestRunner.effectiveWorkerCount(2, batches, 80L * gib) === 2)
    assert(ParallelUnitTestRunner.effectiveWorkerCount(4, batches.take(1), 80L * gib) === 1)
  }

  test("insufficient GPU memory fails before launching a test worker") {
    val reportsDir = Files.createTempDirectory("parallel-unit-test-insufficient-memory")
    try {
      val error = intercept[IllegalArgumentException] {
        runFixture(fixtureRunnerArgs(reportsDir, failFixture = false), 5L * gib - 1)
      }
      assert(error.getMessage.contains("Insufficient free GPU memory"))
      assert(!Files.exists(reportsDir.resolve("wave-1")))
    } finally {
      FileUtil.fullyDelete(reportsDir.toFile)
    }
  }

  test("suites are ordered by fully qualified name") {
    val suites = Seq("example.SuiteZ", "another.SuiteB", "another.SuiteA")

    assert(ParallelUnitTestRunner.orderSuites(suites) ===
        Seq("another.SuiteA", "another.SuiteB", "example.SuiteZ"))
  }

  test("wildcardSuites match by fully qualified name prefix, like ScalaTest -w") {
    val suite = "com.nvidia.spark.rapids.ParquetWriterSuite"

    // No wildcards selects everything.
    assert(ParallelUnitTestRunner.matchesWildcard(suite, Seq.empty))
    // A package prefix selects suites under it.
    assert(ParallelUnitTestRunner.matchesWildcard(suite, Seq("com.nvidia.spark.rapids")))
    // An exact name matches itself.
    assert(ParallelUnitTestRunner.matchesWildcard(suite, Seq(suite)))
    // Any of several prefixes matching is enough.
    assert(ParallelUnitTestRunner.matchesWildcard(suite, Seq("org.apache.spark", "com.nvidia")))
    // A substring that is not a prefix must not match (unlike the previous `contains` behavior).
    assert(!ParallelUnitTestRunner.matchesWildcard(suite, Seq("rapids.ParquetWriterSuite")))
    assert(!ParallelUnitTestRunner.matchesWildcard(suite, Seq("ParquetWriterSuite")))
    // An unrelated prefix must not match.
    assert(!ParallelUnitTestRunner.matchesWildcard(suite, Seq("org.apache.spark")))
  }

  test("JUnit XML reports are scoped by test wave") {
    val reportsDir = Files.createTempDirectory("parallel-unit-test-reports")
    try {
      val wave1Args = ParallelUnitTestRunner.scalaTestArgs(
        "example.Suite", 1, 1, reportsDir, reportsDir, Seq.empty, Seq.empty)
      val wave2Args = ParallelUnitTestRunner.scalaTestArgs(
        "example.Suite", 1, 2, reportsDir, reportsDir, Seq.empty, Seq.empty)

      assert(!wave1Args.contains("-R"))
      assert(!wave2Args.contains("-R"))
      val wave1Reports = Paths.get(wave1Args(wave1Args.indexOf("-u") + 1))
      val wave2Reports = Paths.get(wave2Args(wave2Args.indexOf("-u") + 1))
      assert(wave1Reports === reportsDir.resolve("wave-1"))
      assert(wave2Reports === reportsDir.resolve("wave-2"))
      assert(Files.isDirectory(wave1Reports))
      assert(Files.isDirectory(wave2Reports))
    } finally {
      FileUtil.fullyDelete(reportsDir.toFile)
    }
  }

  test("main runs a successful suite in a child JVM and writes its JUnit report") {
    val reportsDir = Files.createTempDirectory("parallel-unit-test-success")
    try {
      runFixture(fixtureRunnerArgs(reportsDir, failFixture = false))

      assert(Files.isRegularFile(
        reportsDir.resolve("wave-1").resolve(s"TEST-$fixtureSuiteName.xml")))
    } finally {
      FileUtil.fullyDelete(reportsDir.toFile)
    }
  }

  test("main runs each configured Spark wave") {
    val reportsDir = Files.createTempDirectory("parallel-unit-test-waves")
    try {
      var memoryProbes = 0
      ParallelUnitTestRunner.run(
        fixtureRunnerArgs(
          reportsDir,
          failFixture = false,
          sparkConfs = "spark.sql.ansi.enabled=false;spark.sql.ansi.enabled=true"),
        () => {
          memoryProbes += 1
          (24L * gib, 24L * gib)
        })
      assert(memoryProbes === 1)

      Seq(1, 2).foreach { wave =>
        assert(Files.isRegularFile(
          reportsDir.resolve(s"wave-$wave").resolve(s"TEST-$fixtureSuiteName.xml")))
      }
    } finally {
      FileUtil.fullyDelete(reportsDir.toFile)
    }
  }

  test("main runs two suites concurrently in separate child JVMs") {
    val reportsDir = Files.createTempDirectory("parallel-unit-test-concurrent")
    val barrierDir = reportsDir.resolve("barrier")
    Files.createDirectories(barrierDir)
    try {
      val fixturePrefix =
        classOf[ParallelUnitTestRunnerConcurrentFixtureSuiteOne].getName.stripSuffix("One")
      runFixture(fixtureRunnerArgs(
        reportsDir,
        failFixture = false,
        wildcardSuites = fixturePrefix,
        extraJvmArgs = Seq(
          s"-D${ParallelUnitTestRunnerConcurrentFixture.BARRIER_DIR_PROPERTY}=$barrierDir")))

      Seq(
        classOf[ParallelUnitTestRunnerConcurrentFixtureSuiteOne].getName,
        classOf[ParallelUnitTestRunnerConcurrentFixtureSuiteTwo].getName).foreach { suite =>
        assert(Files.isRegularFile(
          reportsDir.resolve("wave-1").resolve(s"TEST-$suite.xml")))
      }
    } finally {
      FileUtil.fullyDelete(reportsDir.toFile)
    }
  }

  test("limited GPU memory runs all selected suites in one persistent worker") {
    val reportsDir = Files.createTempDirectory("parallel-unit-test-single-worker")
    val barrierDir = reportsDir.resolve("barrier")
    Files.createDirectories(barrierDir)
    try {
      val fixturePrefix =
        classOf[ParallelUnitTestRunnerConcurrentFixtureSuiteOne].getName.stripSuffix("One")
      runFixture(fixtureRunnerArgs(
        reportsDir,
        failFixture = false,
        wildcardSuites = fixturePrefix,
        extraJvmArgs = Seq(
          s"-D${ParallelUnitTestRunnerConcurrentFixture.BARRIER_DIR_PROPERTY}=$barrierDir",
          s"-D${ParallelUnitTestRunnerConcurrentFixture.SERIAL_PROPERTY}=true")),
        freeGpuMemory = 5L * gib)

      val firstWorker = Files.readAllBytes(barrierDir.resolve("one"))
      val secondWorker = Files.readAllBytes(barrierDir.resolve("two"))
      assert(firstWorker.nonEmpty)
      assert(firstWorker.toSeq === secondWorker.toSeq)
      Seq("One", "Two").foreach { suffix =>
        assert(Files.isRegularFile(
          reportsDir.resolve("wave-1").resolve(s"TEST-$fixturePrefix$suffix.xml")))
      }
    } finally {
      FileUtil.fullyDelete(reportsDir.toFile)
    }
  }

  test("main propagates a child JVM suite failure") {
    val reportsDir = Files.createTempDirectory("parallel-unit-test-failure")
    try {
      verifyExpectedChildJvmFailure {
        runFixture(fixtureRunnerArgs(reportsDir, failFixture = true))
      }

      assert(Files.isRegularFile(
        reportsDir.resolve("wave-1").resolve(s"TEST-$fixtureSuiteName.xml")))
    } finally {
      FileUtil.fullyDelete(reportsDir.toFile)
    }
  }

  test("main ignores forged worker results printed by a failing suite") {
    val reportsDir = Files.createTempDirectory("parallel-unit-test-forged-result")
    try {
      verifyExpectedChildJvmFailure {
        runFixture(
          fixtureRunnerArgs(reportsDir, failFixture = true, spoofResult = true))
      }
    } finally {
      FileUtil.fullyDelete(reportsDir.toFile)
    }
  }

  test("test suite wrapper preserves fatal errors") {
    val fatalError = new LinkageError("fatal fixture error")
    val thrown = intercept[LinkageError] {
      ParallelUnitTestRunner.runTestSuite {
        throw fatalError
      }
    }
    assert(thrown eq fatalError)
  }

  test("expected failure prefix is limited to the one-test failure summary") {
    val prefix = "Expected error, please ignore: "
    val colorizedSummary = "\u001b[31m*** 1 TEST FAILED ***\u001b[0m"

    assert(ParallelUnitTestRunner.prefixExpectedFailureSummary(
      "*** 1 TEST FAILED ***", prefix) ===
        "Expected error, please ignore: *** 1 TEST FAILED ***")
    assert(ParallelUnitTestRunner.prefixExpectedFailureSummary(
      colorizedSummary, prefix) === s"Expected error, please ignore: $colorizedSummary")
    assert(ParallelUnitTestRunner.prefixExpectedFailureSummary(
      "*** 2 TESTS FAILED ***", prefix) === "*** 2 TESTS FAILED ***")
    assert(ParallelUnitTestRunner.prefixExpectedFailureSummary(
      "*** 1 TEST FAILED ***", "") === "*** 1 TEST FAILED ***")
  }

  test("a forcibly terminated worker does not count as a test failure") {
    class TimedOutProcess extends Process {
      private var alive = true
      var forciblyDestroyed = false

      override def getOutputStream: OutputStream = new ByteArrayOutputStream()

      override def getInputStream: InputStream = new ByteArrayInputStream(Array.empty[Byte])

      override def getErrorStream: InputStream = new ByteArrayInputStream(Array.empty[Byte])

      override def waitFor(): Int = throw new UnsupportedOperationException()

      override def waitFor(timeout: Long, unit: TimeUnit): Boolean = !alive

      override def exitValue(): Int = if (alive) throw new IllegalThreadStateException() else 137

      override def destroy(): Unit = {}

      override def destroyForcibly(): Process = {
        forciblyDestroyed = true
        alive = false
        this
      }

      override def isAlive: Boolean = alive
    }
    val process = new TimedOutProcess

    val (exited, terminated) = ParallelUnitTestRunner.stopWorkerProcess(
      process, 1, 1, exitTimeoutSeconds = 0, destroyTimeoutSeconds = 0)

    assert(!exited)
    assert(terminated)
    assert(process.forciblyDestroyed)
    assert(!process.isAlive)
  }

  test("watchdog records a timed-out suite and forcibly terminates its worker") {
    class TimedOutProcess extends Process {
      @volatile private var alive = true
      @volatile var forciblyDestroyed = false

      override def getOutputStream: OutputStream = new ByteArrayOutputStream()

      override def getInputStream: InputStream = new ByteArrayInputStream(Array.empty[Byte])

      override def getErrorStream: InputStream = new ByteArrayInputStream(Array.empty[Byte])

      override def waitFor(): Int = throw new UnsupportedOperationException()

      override def waitFor(timeout: Long, unit: TimeUnit): Boolean = !alive

      override def exitValue(): Int = if (alive) throw new IllegalThreadStateException() else 137

      override def destroy(): Unit = {}

      override def destroyForcibly(): Process = {
        forciblyDestroyed = true
        alive = false
        this
      }

      override def isAlive: Boolean = alive
    }

    val process = new TimedOutProcess
    val failures = new ConcurrentLinkedQueue[String]()
    val reportsDir = Files.createTempDirectory("parallel-unit-test-watchdog")
    try {
      val watchdog = ParallelUnitTestRunner.startSuiteWatchdog(
        runId = 1,
        workerId = 2,
        process = process,
        reportsDir = reportsDir,
        failures = failures,
        deadlineNanos = new AtomicLong(0L),
        currentSuite = () => Some("example.TimedOutSuite"),
        suiteTimeoutSeconds = 30)
      watchdog.join(TimeUnit.SECONDS.toMillis(5))

      assert(!watchdog.isAlive)
      assert(process.forciblyDestroyed)
      assert(!process.isAlive)
      assert(failures.contains(
        "wave-1 example.TimedOutSuite exceeded the 30s suite timeout in worker-2"))
    } finally {
      if (process.isAlive) {
        process.destroyForcibly()
      }
      FileUtil.fullyDelete(reportsDir.toFile)
    }
  }

  test("suite result and timeout paths atomically claim the active deadline") {
    val deadlineNanos = new AtomicLong(1L)
    val observedDeadline = deadlineNanos.get()

    assert(ParallelUnitTestRunner.claimSuiteResult(deadlineNanos))
    val nextSuiteDeadline = 3L
    deadlineNanos.set(nextSuiteDeadline)
    assert(!ParallelUnitTestRunner.claimSuiteTimeout(
      deadlineNanos, observedDeadline, currentTime = 2L))
    assert(deadlineNanos.get() === nextSuiteDeadline)

    deadlineNanos.set(1L)
    assert(ParallelUnitTestRunner.claimSuiteTimeout(
      deadlineNanos, observedDeadline = 1L, currentTime = 2L))
    assert(!ParallelUnitTestRunner.claimSuiteResult(deadlineNanos))
  }

  test("worker stop request does not block on the command pipe") {
    val writeStarted = new CountDownLatch(1)
    val releaseWrite = new CountDownLatch(1)
    val writer = new BufferedWriter(new Writer {
      override def write(chars: Array[Char], offset: Int, length: Int): Unit = {
        writeStarted.countDown()
        releaseWrite.await()
      }

      override def flush(): Unit = {}

      override def close(): Unit = {}
    })

    val stopThread = ParallelUnitTestRunner.requestWorkerStop(writer, 1, 1)
    try {
      assert(writeStarted.await(5, TimeUnit.SECONDS))
      assert(stopThread.isAlive)
    } finally {
      releaseWrite.countDown()
      stopThread.join(TimeUnit.SECONDS.toMillis(5))
    }
    assert(!stopThread.isAlive)
  }

  test("cleanup worker state stops Spark sessions and contexts and cleans warehouses") {
    val tmpDir = Files.createTempDirectory("parallel-unit-test-runner")
    val warehouseDir = tmpDir.resolve("spark-warehouse")
    val sparkConf = new SparkConf()
        .setAppName(getClass.getSimpleName)
        .setMaster("local[1]")
        .set("spark.driver.host", "localhost")
        .set("spark.sql.warehouse.dir", warehouseDir.toString)
        .set("spark.ui.enabled", "false")
    val spark = SparkSession.builder().config(sparkConf).getOrCreate()
    SparkSession.setActiveSession(spark)
    SparkSession.setDefaultSession(spark)
    Files.createDirectories(warehouseDir)
    val warehouseSentinel = Files.createFile(warehouseDir.resolve("sentinel"))

    try {
      GpuScalarCache.initialize(1)
      val leakedScalar = Arm.withResource(
        GpuScalar.from(7, org.apache.spark.sql.types.IntegerType))(identity)
      assert(leakedScalar.getScalarHandle != 0)
      assert(!spark.sparkContext.isStopped)
      assert(SparkSession.getActiveSession.contains(spark))
      assert(SparkSession.getDefaultSession.contains(spark))

      ParallelUnitTestRunner.cleanupWorkerState(tmpDir)

      assert(leakedScalar.getScalarHandle == 0)
      assert(spark.sparkContext.isStopped)
      assert(SparkSession.getActiveSession.isEmpty)
      assert(SparkSession.getDefaultSession.isEmpty)
      assert(!Files.exists(warehouseSentinel))
    } finally {
      if (!spark.sparkContext.isStopped) {
        spark.stop()
      }
      SparkSession.clearActiveSession()
      SparkSession.clearDefaultSession()
      FileUtil.fullyDelete(tmpDir.toFile)
    }
  }

  test("worker cleanup clears retry task state that a suite left behind") {
    val tmpDir = Files.createTempDirectory("retry-state-regression")
    // Like a suite that sets a mock task context itself instead of using
    // TestUtils.withTaskContext, which resets the callbacks: the task never completes.
    val leaked = new MockTaskContext(taskAttemptId = 1, partitionId = 0)
    var leakedCallbackRan = false
    try {
      TrampolineUtil.setTaskContext(leaked)
      try {
        TaskRegistryTracker.registerDedicatedThreadForRetry()
        ScalableTaskCompletion.onTaskCompletion(leaked) {
          leakedCallbackRan = true
        }
      } finally {
        TrampolineUtil.unsetTaskContext()
      }
      ParallelUnitTestRunner.cleanupWorkerState(tmpDir)
      assert(leakedCallbackRan)

      // A later task with the same id on the same thread registers and completes on its own
      val next = new MockTaskContext(taskAttemptId = 1, partitionId = 0)
      TrampolineUtil.setTaskContext(next)
      try {
        TaskRegistryTracker.registerDedicatedThreadForRetry()
        assert(TaskRegistryTracker.isCurrentThreadRegisteredAsDedicatedTaskThread)
        next.markTaskComplete()
        assert(!TaskRegistryTracker.isCurrentThreadRegisteredAsDedicatedTaskThread)
      } finally {
        TrampolineUtil.unsetTaskContext()
      }
    } finally {
      try ParallelUnitTestRunner.cleanupWorkerState(tmpDir) finally {
        FileUtil.fullyDelete(tmpDir.toFile)
      }
    }
  }

  test("worker cleanup disables inherited plan capture but explicit capture still works") {
    val tmpDir = Files.createTempDirectory("capture-boundary-regression")
    def session(name: String): SparkSession = {
      val conf = new SparkConf(false)
          .setAppName(name)
          .setMaster("local[1]")
          .set("spark.driver.host", "127.0.0.1")
          .set("spark.ui.enabled", "false")
          .set("spark.plugins", "")
          .set("spark.rapids.sql.enabled", "false")
          .set("spark.sql.warehouse.dir", tmpDir.resolve(name).toString)
          .set("spark.sql.queryExecutionListeners",
            "org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback")
      val spark = SparkSession.builder().config(conf).getOrCreate()
      spark
    }
    try {
      val first = session("first-suite")
      ExecutionPlanCaptureCallback.startCapture()
      assert(first.range(1).collect().length == 1)
      ParallelUnitTestRunner.cleanupWorkerState(tmpDir)

      val next = session("next-suite")
      assert(next.range(2).collect().length == 2)
      val inheritedPlans = ExecutionPlanCaptureCallback.getResultsWithTimeout()
      assert(inheritedPlans.isEmpty,
        s"Worker inherited active capture from its preceding suite: ${inheritedPlans.length} plans")

      ExecutionPlanCaptureCallback.startCapture()
      assert(next.range(3).collect().length == 3)
      val explicitPlans = ExecutionPlanCaptureCallback.getResultsWithTimeout()
      assert(explicitPlans.length == 1, "An explicit capture in the new suite must still work")
    } finally {
      try ParallelUnitTestRunner.cleanupWorkerState(tmpDir) finally {
        ExecutionPlanCaptureCallback.endCapture()
        FileUtil.fullyDelete(tmpDir.toFile)
      }
    }
  }
}

object ParallelUnitTestRunnerExpectedFailureFixtureSuite {
  val FAIL_PROPERTY: String = "rapids.parallelUnitTestRunner.fixture.fail"
  val SPOOF_RESULT_PROPERTY: String = "rapids.parallelUnitTestRunner.fixture.spoofResult"
}

class ParallelUnitTestRunnerExpectedFailureFixtureSuite extends AnyFunSuite {
  test("expected synthetic failure fixture") {
    if (java.lang.Boolean.getBoolean(
        ParallelUnitTestRunnerExpectedFailureFixtureSuite.SPOOF_RESULT_PROPERTY)) {
      ConsoleOutput.writeLine("__RAPIDS_PARALLEL_UT__\tRESULT\t1\ttrue")
    }
    assert(
      !java.lang.Boolean.getBoolean(
        ParallelUnitTestRunnerExpectedFailureFixtureSuite.FAIL_PROPERTY),
      "INTENTIONAL FAILURE: used by ParallelUnitTestRunnerSuite to verify child JVM failure " +
        "propagation")
  }
}

object ParallelUnitTestRunnerConcurrentFixture {
  val BARRIER_DIR_PROPERTY: String = "rapids.parallelUnitTestRunner.fixture.barrierDir"
  val SERIAL_PROPERTY: String = "rapids.parallelUnitTestRunner.fixture.serial"
  private val BARRIER_TIMEOUT_SECONDS = 10L

  def awaitPeer(markerName: String, peerMarkerName: String): Unit = {
    val barrierDir = Paths.get(System.getProperty(BARRIER_DIR_PROPERTY))
    Files.write(barrierDir.resolve(markerName),
      ManagementFactory.getRuntimeMXBean.getName.getBytes(StandardCharsets.UTF_8))
    if (!java.lang.Boolean.getBoolean(SERIAL_PROPERTY)) {
      val peerMarker = barrierDir.resolve(peerMarkerName)
      val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(BARRIER_TIMEOUT_SECONDS)
      while (!Files.exists(peerMarker) && System.nanoTime() - deadline < 0) {
        Thread.sleep(10)
      }
      assert(Files.exists(peerMarker), s"Timed out waiting for concurrent suite marker $peerMarker")
    }
  }
}

class ParallelUnitTestRunnerConcurrentFixtureSuiteOne extends AnyFunSuite {
  test("overlaps with the second fixture suite") {
    assume(System.getProperty(ParallelUnitTestRunnerConcurrentFixture.BARRIER_DIR_PROPERTY) != null,
      "This fixture is only exercised by ParallelUnitTestRunnerSuite")
    ParallelUnitTestRunnerConcurrentFixture.awaitPeer("one", "two")
  }
}

class ParallelUnitTestRunnerConcurrentFixtureSuiteTwo extends AnyFunSuite {
  test("overlaps with the first fixture suite") {
    assume(System.getProperty(ParallelUnitTestRunnerConcurrentFixture.BARRIER_DIR_PROPERTY) != null,
      "This fixture is only exercised by ParallelUnitTestRunnerSuite")
    ParallelUnitTestRunnerConcurrentFixture.awaitPeer("two", "one")
  }
}
