/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.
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

import java.util.concurrent.{CompletableFuture, CountDownLatch, Executors, ExecutorService, Future, TimeUnit}
import java.util.concurrent.locks.ReentrantReadWriteLock

import ai.rapids.cudf.{Cuda, DeviceMemoryBuffer, HostMemoryBuffer, PinnedMemoryPool, Rmm, RmmAllocationMode}
import com.nvidia.spark.rapids.Arm.withResource
import org.scalatest.funsuite.AnyFunSuite

class StagedCopyServiceSuite extends AnyFunSuite {
  private def configured(enabled: Boolean, threads: Int = 2)(body: => Unit): Unit = {
    val properties = Map(
      "enabled" -> enabled.toString, "disabled" -> "false",
      "h2d.disabled" -> "false", "d2h.disabled" -> "false",
      "threads" -> threads.toString, "chunk.bytes" -> "1024", "min.bytes" -> "0")
      .map { case (key, value) => "ai.rapids.cudf.pageable.staged.copy." + key -> value }
    val previous = properties.keys.map(k => k -> Option(System.getProperty(k))).toMap
    StagedCopyService.shutdown()
    PinnedMemoryPool.shutdown()
    properties.foreach { case (k, v) => System.setProperty(k, v) }
    val ownRmm = !Rmm.isInitialized
    if (ownRmm) Rmm.initialize(RmmAllocationMode.CUDA_DEFAULT, null, 0)
    try {
      PinnedMemoryPool.initialize(2048)
      body
    } finally {
      StagedCopyService.shutdown()
      PinnedMemoryPool.shutdown()
      if (ownRmm) Rmm.shutdown()
      previous.foreach {
        case (k, Some(v)) => System.setProperty(k, v)
        case (k, None) => System.clearProperty(k)
      }
    }
  }

  test("a failed stream drain uses device completion and preserves the original failure") {
    val failure = new IllegalStateException("stream failure")
    var drained = false
    var quarantined = false
    val actual = intercept[IllegalStateException] {
      CopyPipeline.synchronizeWithFallback(() => throw failure,
        () => drained = true, _ => quarantined = true)
    }
    assert(actual eq failure)
    assert(drained)
    assert(!quarantined)
  }

  test("failed stream and device drains quarantine before propagating the failure") {
    val failure = new IllegalStateException("stream failure")
    val deviceFailure = new IllegalStateException("device failure")
    var quarantined = false
    val actual = intercept[IllegalStateException] {
      CopyPipeline.synchronizeWithFallback(() => throw failure,
        () => throw deviceFailure, error => {
          assert(error eq failure)
          quarantined = true
        })
    }
    assert(actual eq failure)
    assert(quarantined)
    assert(actual.getSuppressed.toSeq == Seq(deviceFailure))
  }

  test("the default cutoff skips requests smaller than 16 MiB") {
    configured(true) {
      System.clearProperty("ai.rapids.cudf.pageable.staged.copy.min.bytes")
      StagedCopyService.initialize()
      assert(StagedCopyService.isBelowMinimum(16L * 1024 * 1024 - 1))
      assert(!StagedCopyService.isBelowMinimum(16L * 1024 * 1024))
    }
  }

  test("disabled staging reserves no pinned memory") {
    configured(false) {
      StagedCopyService.initialize()
      assert(!StagedCopyService.isDeviceToHostStagingEnabled)
      withResource(PinnedMemoryPool.tryAllocate(2048)) { buffer => assert(buffer != null) }
    }
  }

  test("partial initialization returns all pinned reservations") {
    configured(true, threads = 3) {
      intercept[IllegalStateException] { StagedCopyService.initialize() }
      assert(!StagedCopyService.isDeviceToHostStagingEnabled)
      withResource(PinnedMemoryPool.tryAllocate(2048)) { buffer => assert(buffer != null) }
    }
  }

  test("concurrent round trips preserve offsets and caller stream ordering") {
    configured(true) {
      StagedCopyService.initialize()
      assert(PinnedMemoryPool.tryAllocate(1) == null)
      val deviceId = Cuda.getDevice
      val callers = Executors.newFixedThreadPool(4)
      val start = new CountDownLatch(1)
      try {
        val copies = (0 until 4).map { seed =>
          callers.submit(new Runnable {
            override def run(): Unit = {
              Cuda.setDevice(deviceId)
              assert(start.await(10, TimeUnit.SECONDS))
              val pattern = Array.tabulate[Byte](4097)(i => (i + seed).toByte)
              withResource(HostMemoryBuffer.allocateRaw(8192)) { source =>
                withResource(HostMemoryBuffer.allocateRaw(8192)) { result =>
                  withResource(DeviceMemoryBuffer.allocate(8192)) { device =>
                    withResource(new Cuda.Stream(true)) { stream =>
                      source.setBytes(11, pattern, 0, pattern.length)
                      // An ordinary producer queued before the staged D2H.
                      device.copyFromHostBufferAsync(7, source, 11, pattern.length, stream)
                      StagedCopyService.copyDeviceToPageableHost(result, 13,
                        device, 7, pattern.length, stream)
                      // A queued D2H producer must finish before the CPU H2H fill reads it.
                      result.setMemory(13, pattern.length, 0.toByte)
                      result.copyFromMemoryBufferAsync(13, device, 7, pattern.length, stream)
                      StagedCopyService.copyPageableHostToDevice(device, 17,
                        result, 13, pattern.length, stream)
                      // An ordinary consumer after synchronous staged H2D return.
                      source.copyFromMemoryBuffer(19, device, 17, pattern.length, stream)
                      val actual = new Array[Byte](pattern.length)
                      source.getBytes(actual, 0, 19, actual.length)
                      assert(actual.sameElements(pattern))
                    }
                  }
                }
              }
            }
          })
        }
        start.countDown()
        copies.foreach(_.get(30, TimeUnit.SECONDS))
        assert(StagedCopyService.getDeviceToHostCalls == 4)
        assert(StagedCopyService.getHostToDeviceCalls == 4)
      } finally {
        start.countDown()
        callers.shutdown()
        assert(callers.awaitTermination(30, TimeUnit.SECONDS))
      }
      StagedCopyService.shutdown()
      withResource(PinnedMemoryPool.tryAllocate(2048)) { buffer => assert(buffer != null) }
    }
  }

  private def copyExecutor: ExecutorService = {
    val field = classOf[StagedCopyService].getDeclaredField("executor")
    field.setAccessible(true)
    field.get(null).asInstanceOf[ExecutorService]
  }

  test("small copies can finish while another worker is occupied") {
    configured(true) {
      StagedCopyService.initialize()
      val entered = new CountDownLatch(1)
      val release = new CountDownLatch(1)
      val blocked = copyExecutor.submit(new Runnable {
        override def run(): Unit = {
          entered.countDown()
          assert(release.await(30, TimeUnit.SECONDS))
        }
      })
      val callers = Executors.newSingleThreadExecutor()
      val deviceId = Cuda.getDevice
      try {
        assert(entered.await(10, TimeUnit.SECONDS))
        withResource(HostMemoryBuffer.allocateRaw(512)) { host =>
          withResource(DeviceMemoryBuffer.allocate(512)) { device =>
            host.setMemory(0, 512, 37.toByte)
            device.copyFromHostBuffer(host)
            host.setMemory(0, 512, 0.toByte)
            val copy = callers.submit(new Runnable {
              override def run(): Unit = {
                Cuda.setDevice(deviceId)
                StagedCopyService.copyDeviceToPageableHost(host, 0, device, 0,
                  512, Cuda.DEFAULT_STREAM)
              }
            })
            try {
              copy.get(10, TimeUnit.SECONDS)
              assert(host.getByte(511) == 37.toByte)
              assert(!blocked.isDone)
            } finally {
              release.countDown()
              copy.get(10, TimeUnit.SECONDS)
            }
          }
        }
      } finally {
        release.countDown()
        blocked.get(10, TimeUnit.SECONDS)
        callers.shutdown()
        assert(callers.awaitTermination(30, TimeUnit.SECONDS))
      }
    }
  }

  private def lifecycle: ReentrantReadWriteLock = {
    val field = classOf[StagedCopyService].getDeclaredField("LIFECYCLE")
    field.setAccessible(true)
    field.get(null).asInstanceOf[ReentrantReadWriteLock]
  }

  private def awaitCondition(condition: => Boolean): Unit = {
    val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10)
    while (!condition && System.nanoTime() < deadline) Thread.`yield`()
    assert(condition)
  }

  test("shutdown waits for an accepted copy queued behind workers") {
    configured(true) {
      StagedCopyService.initialize()
      val entered = new CountDownLatch(2)
      val release = new CountDownLatch(1)
      (0 until 2).foreach(_ => copyExecutor.submit(new Runnable {
        override def run(): Unit = {
          entered.countDown()
          assert(release.await(30, TimeUnit.SECONDS))
        }
      }))
      assert(entered.await(10, TimeUnit.SECONDS))
      val callers = Executors.newFixedThreadPool(2)
      val deviceId = Cuda.getDevice
      try {
        withResource(HostMemoryBuffer.allocateRaw(4096)) { host =>
          withResource(DeviceMemoryBuffer.allocate(4096)) { device =>
            host.setMemory(0, 4096, 42.toByte)
            device.copyFromHostBuffer(host)
            val copy = callers.submit(new Runnable {
              override def run(): Unit = {
                Cuda.setDevice(deviceId)
                StagedCopyService.copyDeviceToPageableHost(host, 0, device, 0,
                  4096, Cuda.DEFAULT_STREAM)
              }
            })
            try {
              awaitCondition(lifecycle.getReadLockCount > 0)
              val stop = callers.submit(new Runnable {
                override def run(): Unit = {
                  Cuda.setDevice(deviceId)
                  StagedCopyService.shutdown()
                }
              })
              awaitCondition(lifecycle.hasQueuedThreads)
              assert(!stop.isDone)
              release.countDown()
              copy.get(10, TimeUnit.SECONDS)
              stop.get(10, TimeUnit.SECONDS)
              assert(host.getByte(4095) == 42.toByte)
            } finally {
              release.countDown()
              copy.get(10, TimeUnit.SECONDS)
            }
          }
        }
      } finally {
        release.countDown()
        callers.shutdown()
        assert(callers.awaitTermination(30, TimeUnit.SECONDS))
      }
    }
  }

  test("later submission rejection drains the first worker before returning") {
    configured(true) {
      StagedCopyService.initialize()
      copyExecutor.shutdown()
      val field = classOf[StagedCopyService].getDeclaredField("executor")
      field.setAccessible(true)
      val rejecting = new java.util.concurrent.ThreadPoolExecutor(2, 2, 0L,
          TimeUnit.MILLISECONDS, new java.util.concurrent.LinkedBlockingQueue[Runnable]()) {
        private var submissions = 0
        override def execute(task: Runnable): Unit = {
          submissions += 1
          if (submissions == 2) throw new java.util.concurrent.RejectedExecutionException()
          super.execute(task)
        }
      }
      field.set(null, rejecting)
      withResource(HostMemoryBuffer.allocateRaw(4096)) { host =>
        withResource(DeviceMemoryBuffer.allocate(4096)) { device =>
          host.setMemory(0, 4096, 19.toByte)
          device.copyFromHostBuffer(host)
          intercept[IllegalStateException] {
            StagedCopyService.copyDeviceToPageableHost(host, 0, device, 0,
              4096, Cuda.DEFAULT_STREAM)
          }
          // The accepted worker owns all chunks and must have drained before this return.
          assert(host.getByte(4095) == 19.toByte)
        }
      }
    }
  }

  test("interruption drains accepted work before restoring interrupt status") {
    val entered = new CountDownLatch(1)
    val pending = new CompletableFuture[Void]() {
      override def get(): Void = {
        try {
          super.get()
        } catch {
          case e: InterruptedException =>
            // Do not complete the future until get has observed the interruption.
            entered.countDown()
            throw e
        }
      }
    }
    val executor = Executors.newSingleThreadExecutor()
    try {
      val result = executor.submit(new java.util.concurrent.Callable[Boolean] {
        override def call(): Boolean = {
          Thread.currentThread().interrupt()
          val error = StagedCopyService.drain(
            java.util.Arrays.asList[Future[_]](pending), null)
          error.isInstanceOf[InterruptedException] && Thread.currentThread().isInterrupted
        }
      })
      assert(entered.await(10, TimeUnit.SECONDS))
      assert(!result.isDone)
      pending.complete(null)
      assert(result.get(10, TimeUnit.SECONDS))
    } finally {
      pending.complete(null)
      executor.shutdown()
    }
  }

  test("worker failure still drains later accepted futures") {
    val failed = new CompletableFuture[Void]()
    val pending = new CompletableFuture[Void]()
    val error = new IllegalStateException("injected worker failure")
    failed.completeExceptionally(error)
    val executor = Executors.newSingleThreadExecutor()
    try {
      val result = executor.submit(new java.util.concurrent.Callable[Throwable] {
        override def call(): Throwable = StagedCopyService.drain(
          java.util.Arrays.asList[Future[_]](failed, pending), null)
      })
      assert(!result.isDone)
      pending.complete(null)
      assert(result.get(10, TimeUnit.SECONDS) eq error)
    } finally {
      pending.complete(null)
      executor.shutdown()
    }
  }
}
