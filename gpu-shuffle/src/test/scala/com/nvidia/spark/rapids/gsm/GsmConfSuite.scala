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

import java.util.logging.{Handler, Level, Logger, LogRecord}

import scala.collection.JavaConverters._
import scala.collection.mutable.ArrayBuffer

import org.scalatest.funsuite.AnyFunSuite

/** GsmConf: defaults, parsing, system property over conf map, and unknown-key warnings. */
class GsmConfSuite extends AnyFunSuite {

  private val MiB = 1L << 20

  private def conf(kv: (String, String)*): GsmConf = new GsmConf(kv.toMap.asJava)

  /** Run `body` with system property `key` set to `value`, then restore it. */
  private def withSysProp[T](key: String, value: String)(body: => T): T = {
    val old = System.getProperty(key)
    System.setProperty(key, value)
    try body finally {
      if (old == null) System.clearProperty(key) else System.setProperty(key, old)
    }
  }

  /** Run `body` and return the WARNING messages GsmConf logged. */
  private def warnings(body: => Unit): Seq[String] = {
    val logger = Logger.getLogger(classOf[GsmConf].getName)
    val lines = ArrayBuffer[String]()
    val handler = new Handler {
      override def publish(r: LogRecord): Unit =
        if (r.getLevel == Level.WARNING) lines.synchronized { lines += r.getMessage }
      override def flush(): Unit = {}
      override def close(): Unit = {}
    }
    logger.addHandler(handler)
    try body finally logger.removeHandler(handler)
    lines.synchronized(lines.toList)
  }

  test("defaults with an empty conf map") {
    val c = conf()
    assert(c.pinnedPoolSize() === 2048 * MiB)
    assert(c.ingestBudgetBytes() === 2048 * MiB)
    assert(c.maxCompressedCachedMb() === 28000)
    assert(c.compressedPoolWaitTimeoutMs() === 300000L)
    assert(c.compressAlgo() === "lz4")
    assert(c.compressZstdLevel() === "1")
    assert(c.lz4BlockSize() === 32 * 1024L)
    val halfCores = math.max(1, Runtime.getRuntime.availableProcessors() / 2)
    assert(c.codecCompressThreads() === math.min(16, halfCores))
    assert(c.compressGroupSize(7) === 7)
    assert(c.compressLogMs() === 200L)
    assert(c.compressScratchRetainBytes() === 128 * MiB)
    assert(!c.dropLocalAfterDisk())
    assert(!c.diskSinkDisabled())
    assert(c.diskSinkThreads() === 128)
    assert(!c.diskSinkPerFileQueue())
    assert(!c.diskSinkDirectIO())
    assert(!c.diskSinkDirectIOZeroCopy())
    assert(!c.diskFutureAtime())
    assert(c.nvtxEnabled())
  }

  test("a null conf map uses the defaults") {
    val c = new GsmConf(null)
    assert(c.pinnedPoolSize() === 2048 * MiB)
    assert(c.compressAlgo() === "lz4")
  }

  test("conf map values are parsed by type") {
    val c = conf(
      "spark.cudf.gsm.pinnedPoolSize" -> "4g",
      "spark.cudf.gsm.ingestBudgetBytes" -> "512m",
      "spark.cudf.gsm.maxCompressedCachedMB" -> " 1000 ",
      "spark.cudf.gsm.compressedPoolWaitTimeoutMs" -> "0",
      "spark.cudf.gsm.compress.algo" -> " ZSTD ",
      "spark.cudf.gsm.compress.zstdLevel" -> "-5",
      "spark.cudf.gsm.compress.lz4BlockSize" -> "64k",
      "spark.cudf.gsm.codecCompressThreads" -> "3",
      "spark.cudf.gsm.compress.groupSize" -> "5",
      "spark.cudf.gsm.compress.logMs" -> "10",
      "spark.cudf.gsm.compress.scratchRetainBytes" -> "1m",
      "spark.cudf.gsm.compress.dropLocalAfterDisk" -> "true",
      "spark.cudf.gsm.diskSink.disabled" -> "TRUE",
      "spark.cudf.gsm.diskSinkThreads" -> "4",
      "spark.cudf.gsm.diskSink.perFileQueue" -> "true",
      "spark.cudf.gsm.diskSink.directIO" -> "true",
      "spark.cudf.gsm.diskSink.directIOZeroCopy" -> "true",
      "spark.cudf.gsm.disk.futureAtime" -> "true")
    assert(c.pinnedPoolSize() === 4096 * MiB)
    assert(c.ingestBudgetBytes() === 512 * MiB)
    assert(c.maxCompressedCachedMb() === 1000)
    assert(c.compressedPoolWaitTimeoutMs() === 0L)
    assert(c.compressAlgo() === "zstd")
    assert(c.compressZstdLevel() === "-5")
    assert(c.lz4BlockSize() === 64 * 1024L)
    assert(c.codecCompressThreads() === 3)
    assert(c.compressGroupSize(7) === 5)
    assert(c.compressLogMs() === 10L)
    assert(c.compressScratchRetainBytes() === MiB)
    assert(c.dropLocalAfterDisk())
    assert(c.diskSinkDisabled())
    assert(c.diskSinkThreads() === 4)
    assert(c.diskSinkPerFileQueue())
    assert(c.diskSinkDirectIO())
    assert(c.diskSinkDirectIOZeroCopy())
    assert(c.diskFutureAtime())
  }

  test("a byte size without a unit is bytes") {
    val c = conf("spark.cudf.gsm.compress.scratchRetainBytes" -> "4096")
    assert(c.compressScratchRetainBytes() === 4096L)
  }

  test("ingestBudgetBytes defaults to the configured pinnedPoolSize") {
    assert(conf("spark.cudf.gsm.pinnedPoolSize" -> "1g").ingestBudgetBytes() === 1024 * MiB)
  }

  test("maxCompressedCachedMB defaults to pageablePoolBytes in MiB, rounded up") {
    assert(conf("spark.cudf.gsm.pageablePoolBytes" -> "3g").maxCompressedCachedMb() === 3072)
    assert(conf("spark.cudf.gsm.pageablePoolBytes" -> "1025k").maxCompressedCachedMb() === 2)
    assert(conf("spark.cudf.gsm.pageablePoolBytes" -> "3g",
      "spark.cudf.gsm.maxCompressedCachedMB" -> "10").maxCompressedCachedMb() === 10)
  }

  test("nvtx.enabled is false only for false, 0, no or off") {
    for (v <- Seq("false", "0", "no", "off", " OFF ", "False")) {
      assert(!conf("spark.cudf.gsm.nvtx.enabled" -> v).nvtxEnabled(), v)
    }
    for (v <- Seq("true", "1", "yes", "on", "anything")) {
      assert(conf("spark.cudf.gsm.nvtx.enabled" -> v).nvtxEnabled(), v)
    }
  }

  test("a boolean other than true is false") {
    assert(!conf("spark.cudf.gsm.diskSink.disabled" -> "yes").diskSinkDisabled())
  }

  test("a system property overrides the conf map") {
    val key = "spark.cudf.gsm.compress.logMs"
    val c = conf(key -> "10")
    withSysProp(key, "20") {
      assert(c.compressLogMs() === 20L)
      assert(conf().compressLogMs() === 20L)
    }
    assert(c.compressLogMs() === 10L)
  }

  test("a malformed number names its key") {
    val cases = Seq[(String, String, GsmConf => Any)](
      ("spark.cudf.gsm.diskSinkThreads", "many", _.diskSinkThreads()),
      ("spark.cudf.gsm.codecCompressThreads", "9999999999", _.codecCompressThreads()),
      ("spark.cudf.gsm.compress.logMs", "1.5", _.compressLogMs()),
      ("spark.cudf.gsm.compress.scratchRetainBytes", "128q", _.compressScratchRetainBytes()),
      ("spark.cudf.gsm.pinnedPoolSize", "1.5g", _.pinnedPoolSize()),
      ("spark.cudf.gsm.pageablePoolBytes", "lots", _.maxCompressedCachedMb()))
    for ((key, value, read) <- cases) {
      val e = intercept[IllegalArgumentException](read(conf(key -> value)))
      assert(e.getMessage.startsWith(s"$key=$value is not "), e.getMessage)
      assert(e.getCause.isInstanceOf[NumberFormatException], key)
    }
  }

  test("unrecognizedKeys lists GSM keys no accessor reads, sorted") {
    val m = Map(
      "spark.cudf.gsm.zzz" -> "1",
      "spark.cudf.gsm.compress.algoo" -> "lz4",
      "spark.cudf.gsm.compress.algo" -> "lz4",
      "spark.cudf.other" -> "1",
      "spark.executor.memory" -> "1g").asJava
    assert(GsmConf.unrecognizedKeys(m).asScala ===
      Seq("spark.cudf.gsm.compress.algoo", "spark.cudf.gsm.zzz"))
    assert(GsmConf.unrecognizedKeys(null).isEmpty)
  }

  test("every key an accessor reads is recognized") {
    val keys = Seq("pinnedPoolSize", "ingestBudgetBytes", "pageablePoolBytes",
      "maxCompressedCachedMB", "compressedPoolWaitTimeoutMs", "compress.algo",
      "compress.zstdLevel", "compress.lz4BlockSize", "codecCompressThreads",
      "compress.groupSize", "compress.logMs", "compress.scratchRetainBytes",
      "compress.dropLocalAfterDisk", "diskSink.disabled", "diskSinkThreads",
      "diskSink.perFileQueue", "diskSink.directIO", "diskSink.directIOZeroCopy",
      "disk.futureAtime", "nvtx.enabled").map("spark.cudf.gsm." + _)
    assert(keys.size === 20)
    assert(GsmConf.unrecognizedKeys(keys.map(_ -> "x").toMap.asJava).isEmpty)
  }

  test("construction warns once per unrecognized GSM key") {
    val logged = warnings {
      conf("spark.cudf.gsm.compress.algoo" -> "zstd", "spark.cudf.gsm.compress.algo" -> "lz4",
        "spark.cudf.other" -> "1")
    }
    assert(logged.size === 1, logged)
    assert(logged.head.contains("spark.cudf.gsm.compress.algoo=zstd"))
  }
}
