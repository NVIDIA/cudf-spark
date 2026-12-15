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

import java.util.LinkedHashMap

import scala.collection.JavaConverters._
import scala.util.Try

import com.nvidia.spark.rapids.internal.config.CudfConfKeys
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar.mock

import org.apache.spark.{SparkConf, SparkContext, SparkEnv}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuShuffleEnv, RapidsPrivateUtil}

class CudfConfKeysSuite extends AnyFunSuite {
  private val canonicalSqlEnabled = "spark.cudf.sql.enabled"
  private val legacySqlEnabled = "spark.rapids.sql.enabled"

  test("prefix conversion only changes complete plugin namespace prefixes") {
    assert(CudfConfKeys.canonicalKey(legacySqlEnabled) === canonicalSqlEnabled)
    assert(CudfConfKeys.canonicalKey(canonicalSqlEnabled) === canonicalSqlEnabled)
    assert(CudfConfKeys.legacyKey(canonicalSqlEnabled) === legacySqlEnabled)
    assert(CudfConfKeys.canonicalKey("spark.rapidsx.sql.enabled") ===
      "spark.rapidsx.sql.enabled")
    assert(CudfConfKeys.canonicalKey("other.spark.rapids.sql.enabled") ===
      "other.spark.rapids.sql.enabled")
  }

  test("foreign spark.rapids.* families are neither aliased nor reported") {
    val foreign = "spark.rapids.ml.uvm.enabled"
    assert(!CudfConfKeys.isLegacy(foreign))
    assert(!CudfConfKeys.isCanonical("spark.cudf.ml.uvm.enabled"))
    assert(CudfConfKeys.canonicalKey(foreign) === foreign)

    val input = new LinkedHashMap[String, String]()
    input.put(foreign, "true")
    assert(CudfConfKeys.withAliases(input).asScala === Map(foreign -> "true"))
    assert(new RapidsConf(Map(foreign -> "true")).rapidsConfMap.isEmpty)

    val messages = LogCaptureUtils.captureLogsFrom(Seq(
      "com.nvidia.spark.rapids.RapidsConf")) {
      RapidsConf.warnAboutConfs(mock[SparkContext], Seq(foreign))
    }
    assert(!messages.exists(_.contains("configuration namespace is deprecated")))
  }

  test("bootstrap SparkConf lookup gives canonical values precedence") {
    val canonical = "spark.cudf.shims.spark410db183.enabled"
    val legacy = CudfConfKeys.legacyKey(canonical)
    assert(CudfConfKeys.get(new SparkConf(false), canonical) === null)
    assert(CudfConfKeys.get(new SparkConf(false).set(legacy, "false"), canonical) === "false")
    assert(CudfConfKeys.get(new SparkConf(false).set(canonical, "false"), legacy) === "false")
    val both = new SparkConf(false).set(legacy, "invalid").set(canonical, "true")
    assert(CudfConfKeys.get(both, legacy) === "true")
  }

  test("canonical values win while materializing both aliases") {
    val input = new LinkedHashMap[String, String]()
    input.put(legacySqlEnabled, "false")
    input.put(canonicalSqlEnabled, "true")
    input.put("spark.app.name", "alias-test")

    val resolved = CudfConfKeys.withAliases(input)
    assert(resolved.get(canonicalSqlEnabled) === "true")
    assert(resolved.get(legacySqlEnabled) === "true")
    assert(resolved.get("spark.app.name") === "alias-test")
  }

  test("registered entries expose canonical names and accept both aliases") {
    assert(RapidsConf.SQL_ENABLED.key === canonicalSqlEnabled)
    assert(RapidsConf.SQL_ENABLED.legacyKey === legacySqlEnabled)
    assert(!new RapidsConf(Map(legacySqlEnabled -> "false")).isSqlEnabled)
    assert(!new RapidsConf(Map(canonicalSqlEnabled -> "false")).isSqlEnabled)

    val both = new RapidsConf(Map(
      legacySqlEnabled -> "not-a-boolean",
      canonicalSqlEnabled -> "true"))
    assert(both.isSqlEnabled)
  }

  test("since-version metadata resolves under both aliases") {
    val canonical = RapidsConf.CONCURRENT_GPU_TASKS.key
    assert(canonical === "spark.cudf.sql.concurrentGpuTasks")
    assert(ConfVersionInfo.forKey(canonical).sinceVersion === "0.1.0")
    assert(ConfVersionInfo.forKey(CudfConfKeys.legacyKey(canonical)).sinceVersion === "0.1.0")
    assert(RapidsConf.CONCURRENT_GPU_TASKS.versionInfo.sinceVersion === "0.1.0")
  }

  test("private entries expose canonical names and canonical configuration references") {
    val fileCacheEntry = RapidsPrivateUtil.getPrivateConfigs().find(
      _.key == "spark.cudf.filecache.enabled").get
    assert(!fileCacheEntry.doc.contains("spark.rapids.filecache.maxBytes"))
    assert(fileCacheEntry.doc.contains("spark.cudf.filecache.maxBytes"))
  }

  test("canonical empty and invalid values win instead of falling back to legacy values") {
    val optionalCanonical = RapidsConf.OUTPUT_DEBUG_DUMP_PREFIX.key
    val optionalLegacy = RapidsConf.OUTPUT_DEBUG_DUMP_PREFIX.legacyKey
    val emptyWins = new RapidsConf(Map(optionalLegacy -> "legacy", optionalCanonical -> ""))
    assert(emptyWins.outputDebugDumpPrefix.contains(""))

    val invalidWins = new RapidsConf(Map(
      legacySqlEnabled -> "true",
      canonicalSqlEnabled -> "not-a-boolean"))
    val error = intercept[IllegalArgumentException](invalidWins.isSqlEnabled)
    assert(error.getMessage.contains(canonicalSqlEnabled))
  }

  test("SQLConf entry lookup gives canonical values precedence") {
    val conf = new SQLConf()
    conf.setConfString(legacySqlEnabled, "false")
    assert(!RapidsConf.SQL_ENABLED.get(conf))

    conf.setConfString(canonicalSqlEnabled, "true")
    assert(RapidsConf.SQL_ENABLED.get(conf))
    assert(RapidsConf.contains(conf, legacySqlEnabled))
  }

  test("SparkConf lookup accepts legacy names and gives canonical values precedence") {
    val conf = new SparkConf(false).set(legacySqlEnabled, "false")
    assert(RapidsConf.getOption(conf, canonicalSqlEnabled).contains("false"))
    assert(RapidsConf.contains(conf, legacySqlEnabled))

    conf.set(canonicalSqlEnabled, "true")
    assert(RapidsConf.getOption(conf, legacySqlEnabled).contains("true"))
  }

  test("typed SparkConf lookup handles defaults, legacy fallback, and canonical precedence") {
    val empty = new SparkConf(false)
    assert(RapidsConf.get(empty, RapidsConf.PARTIAL_FILE_BUFFER_MAX_SIZE) ===
      RapidsConf.PARTIAL_FILE_BUFFER_MAX_SIZE.defaultValue)
    assert(RapidsConf.get(empty, RapidsConf.TEST_IO_ENCRYPTION).isEmpty)

    val legacyOnly = new SparkConf(false)
      .set(RapidsConf.PARTIAL_FILE_BUFFER_MAX_SIZE.legacyKey, "4m")
      .set(RapidsConf.TEST_IO_ENCRYPTION.legacyKey, "true")
    assert(RapidsConf.get(legacyOnly, RapidsConf.PARTIAL_FILE_BUFFER_MAX_SIZE) === 4L * 1024 * 1024)
    assert(RapidsConf.get(legacyOnly, RapidsConf.TEST_IO_ENCRYPTION).contains(true))

    val canonicalWins = new SparkConf(false)
      .set(RapidsConf.SQL_ENABLED.legacyKey, "not-a-boolean")
      .set(RapidsConf.SQL_ENABLED.key, "false")
      .set(RapidsConf.OUTPUT_DEBUG_DUMP_PREFIX.legacyKey, "legacy")
      .set(RapidsConf.OUTPUT_DEBUG_DUMP_PREFIX.key, "")
    assert(!RapidsConf.SQL_ENABLED.get(canonicalWins))
    assert(RapidsConf.OUTPUT_DEBUG_DUMP_PREFIX.get(canonicalWins).contains(""))

    val invalidCanonical = new SparkConf(false)
      .set(RapidsConf.SQL_ENABLED.legacyKey, "true")
      .set(RapidsConf.SQL_ENABLED.key, "not-a-boolean")
    val error = intercept[IllegalArgumentException](
      RapidsConf.get(invalidCanonical, RapidsConf.SQL_ENABLED))
    assert(error.getMessage.contains(canonicalSqlEnabled))
  }

  test("Map entry lookup respects null canonical values without falling back to legacy") {
    val conf = Map[String, String](
      canonicalSqlEnabled -> null,
      legacySqlEnabled -> "false")
    assert(RapidsConf.SQL_ENABLED.get(conf) === RapidsConf.SQL_ENABLED.defaultValue)
  }

  test("SQLConf chunked reader memory limit matches RapidsConf semantics") {
    val defaultConf = new SQLConf()
    assert(RapidsConf.isLimitChunkedReaderMemoryUsage(defaultConf))

    val canonicalFalse = new SQLConf()
    canonicalFalse.setConfString(RapidsConf.LIMIT_CHUNKED_READER_MEMORY_USAGE.key, "false")
    assert(!RapidsConf.isLimitChunkedReaderMemoryUsage(canonicalFalse))

    val deprecatedOnly = new SQLConf()
    deprecatedOnly.setConfString(RapidsConf.CHUNKED_SUBPAGE_READER.key, "false")
    val messages = LogCaptureUtils.captureLogsFrom(Seq("com.nvidia.spark.rapids.RapidsConf")) {
      assert(!RapidsConf.isLimitChunkedReaderMemoryUsage(deprecatedOnly))
    }
    assert(messages.exists(_.contains("is deprecated and is replaced by")))

    val matching = new SQLConf()
    matching.setConfString(RapidsConf.LIMIT_CHUNKED_READER_MEMORY_USAGE.key, "false")
    matching.setConfString(RapidsConf.CHUNKED_SUBPAGE_READER.key, "false")
    assert(!RapidsConf.isLimitChunkedReaderMemoryUsage(matching))

    val conflicting = new SQLConf()
    conflicting.setConfString(RapidsConf.LIMIT_CHUNKED_READER_MEMORY_USAGE.key, "true")
    conflicting.setConfString(RapidsConf.CHUNKED_SUBPAGE_READER.key, "false")
    intercept[IllegalStateException](RapidsConf.isLimitChunkedReaderMemoryUsage(conflicting))
  }

  test("GpuShuffleEnv SQLConf overloads short-circuit disabled and unavailable shuffle paths") {
    assume(SparkEnv.get == null, "test expects no active SparkEnv")

    val disabled = new SQLConf()
    disabled.setConfString(RapidsConf.SHUFFLE_MANAGER_ENABLED.key, "false")
    disabled.setConfString(RapidsConf.SHUFFLE_MANAGER_MODE.key, "INVALID_MODE")
    disabled.setConfString(RapidsConf.SQL_MODE.key, "INVALID_SQL_MODE")
    assert(!GpuShuffleEnv.useGPUShuffle(disabled))
    assert(!GpuShuffleEnv.useMultiThreadedShuffle(disabled))

    val ucxWithoutEnv = new SQLConf()
    ucxWithoutEnv.setConfString(RapidsConf.SHUFFLE_MANAGER_ENABLED.key, "true")
    ucxWithoutEnv.setConfString(RapidsConf.SHUFFLE_MANAGER_MODE.key, "UCX")
    ucxWithoutEnv.setConfString(RapidsConf.SQL_MODE.key, "INVALID_SQL_MODE")
    assert(!GpuShuffleEnv.useGPUShuffle(ucxWithoutEnv))
    assert(!GpuShuffleEnv.useMultiThreadedShuffle(ucxWithoutEnv))

    val mtWithoutEnv = new SQLConf()
    mtWithoutEnv.setConfString(RapidsConf.SHUFFLE_MANAGER_ENABLED.key, "true")
    mtWithoutEnv.setConfString(RapidsConf.SHUFFLE_MANAGER_MODE.key, "MULTITHREADED")
    mtWithoutEnv.setConfString(RapidsConf.SQL_MODE.key, "INVALID_SQL_MODE")
    assert(!GpuShuffleEnv.useGPUShuffle(mtWithoutEnv))
    assert(!GpuShuffleEnv.useMultiThreadedShuffle(mtWithoutEnv))
  }

  test("dynamic operator and optimizer cost keys accept legacy aliases") {
    val legacyOperator = "spark.rapids.sql.exec.ProjectExec"
    val canonicalOperator = "spark.cudf.sql.exec.ProjectExec"
    val legacyCost = "spark.rapids.sql.optimizer.gpu.exec.CustomExec"
    val canonicalCost = "spark.cudf.sql.optimizer.gpu.exec.CustomExec"
    val conf = new RapidsConf(Map(
      legacyOperator -> "true",
      canonicalOperator -> "false",
      legacyCost -> "8.5",
      canonicalCost -> "4.25"))

    assert(!conf.isOperatorEnabled(canonicalOperator, incompat = false,
      isDisabledByDefault = false))
    assert(conf.getGpuOperatorCost("CustomExec").contains(4.25))
    assert(conf.isConfExplicitlySet(legacyOperator))
    assert(conf.isConfExplicitlySet(canonicalOperator))
  }

  test("driver-to-executor config map contains resolved values under both aliases") {
    val conf = new RapidsConf(Map(legacySqlEnabled -> "false"))
    val forwarded = conf.rapidsConfMap.asScala
    assert(forwarded(canonicalSqlEnabled) === "false")
    assert(forwarded(legacySqlEnabled) === "false")
  }

  test("legacy configuration warning is aggregated once per application") {
    val sparkContext = mock[SparkContext]
    val messages = LogCaptureUtils.captureLogsFrom(Seq(
      "com.nvidia.spark.rapids.RapidsConf")) {
      RapidsConf.warnAboutConfs(sparkContext,
        Seq(legacySqlEnabled, "spark.rapids.memory.gpu.allocFraction"))
      RapidsConf.warnAboutConfs(sparkContext,
        Seq("spark.rapids.shuffle.mode"))
    }

    val warnings = messages.filter(_.contains("configuration namespace is deprecated"))
    assert(warnings.length === 1)
    assert(warnings.head.contains(s"$legacySqlEnabled -> $canonicalSqlEnabled"))
    assert(!warnings.head.contains("false"))
  }

  test("legacy names shadowed by canonical names are reported once each") {
    val sparkContext = mock[SparkContext]
    val canonicalExplain = RapidsConf.EXPLAIN.key
    val legacyExplain = RapidsConf.EXPLAIN.legacyKey
    val messages = LogCaptureUtils.captureLogsFrom(Seq(
      "com.nvidia.spark.rapids.RapidsConf")) {
      RapidsConf.warnAboutConfs(sparkContext, Seq(legacySqlEnabled))
      // Set later, as a notebook's spark.conf.set would, after the deprecation warning
      RapidsConf.warnAboutConfs(sparkContext,
        Seq(legacySqlEnabled, canonicalExplain, legacyExplain))
      RapidsConf.warnAboutConfs(sparkContext, Seq(canonicalExplain, legacyExplain))
    }

    assert(messages.count(_.contains("configuration namespace is deprecated")) === 1)
    val shadowed = messages.filter(_.contains("names are also set"))
    assert(shadowed.length === 1)
    assert(shadowed.head.contains(s"names are also set: $legacyExplain"))
    assert(!shadowed.head.contains(legacySqlEnabled))
  }

  test("retired settings are reported once per name") {
    val sparkContext = mock[SparkContext]
    val retired = "spark.cudf.sql.hasExtendedYearValues"
    val legacyRetired = CudfConfKeys.legacyKey(retired)
    assert(RapidsConf.retiredConfKeys.contains(retired))
    assert(!RapidsConf.documentedConfs.exists(entry =>
      RapidsConf.retiredConfKeys.contains(entry.key)))
    val messages = LogCaptureUtils.captureLogsFrom(Seq(
      "com.nvidia.spark.rapids.RapidsConf")) {
      RapidsConf.warnAboutConfs(sparkContext, Seq(legacyRetired))
      RapidsConf.warnAboutConfs(sparkContext, Seq(legacyRetired))
      RapidsConf.warnAboutConfs(sparkContext, Seq(retired))
    }

    val warnings = messages.filter(_.contains("no longer have any effect"))
    assert(warnings.length === 2)
    assert(warnings(0).contains(legacyRetired))
    assert(warnings(1).contains(retired))
    assert(!messages.exists(_.contains("configuration namespace is deprecated")))
  }

  test("warnAboutConfs fast path skips clean keys and still logs later warnings") {
    val sparkContext = mock[SparkContext]
    val retired = "spark.cudf.sql.hasExtendedYearValues"
    val messages = LogCaptureUtils.captureLogsFrom(Seq(
      "com.nvidia.spark.rapids.RapidsConf")) {
      RapidsConf.warnAboutConfs(sparkContext, Seq("spark.app.name", canonicalSqlEnabled))
      RapidsConf.warnAboutConfs(sparkContext, Seq(retired))
      RapidsConf.warnAboutConfs(sparkContext, Seq(retired, legacySqlEnabled))
      RapidsConf.warnAboutConfs(sparkContext, Seq(retired, legacySqlEnabled))
    }

    assert(messages.count(_.contains("no longer have any effect")) === 1)
    assert(messages.count(_.contains("configuration namespace is deprecated")) === 1)
  }

  test("the private module's resolver copy agrees with this resolver") {
    // The private module keeps its own copy, which premerge builds against as a snapshot
    val privateKeys: Try[Class[_]] =
      Try(Class.forName("com.nvidia.spark.rapids.internal.CudfConfKeys"))
    assume(privateKeys.isSuccess, "the private module has no resolver copy")
    def call(method: String, key: String): AnyRef =
      privateKeys.get.getMethod(method, classOf[String]).invoke(null, key)

    val documented = RapidsConf.documentedConfs.map(_.key)
    val edgeCases = Seq("", "spark.app.name", "spark.rapids.", "spark.cudf.",
      "spark.rapidsx.sql.enabled", "other.spark.rapids.sql.enabled", "spark.rapids.ml",
      "spark.rapids.ml.", "spark.rapids.ml.uvm.enabled", "spark.cudf.ml.uvm.enabled",
      "spark.rapids.sql.exec.ProjectExec", "spark.cudf.sql.optimizer.gpu.exec.CustomExec")
    val keys = documented.flatMap(key => Seq(key, CudfConfKeys.legacyKey(key))) ++ edgeCases
    keys.foreach { key =>
      assert(call("isCanonical", key) === CudfConfKeys.isCanonical(key), key)
      assert(call("isLegacy", key) === CudfConfKeys.isLegacy(key), key)
      assert(call("canonicalKey", key) === CudfConfKeys.canonicalKey(key), key)
      assert(call("legacyKey", key) === CudfConfKeys.legacyKey(key), key)
    }
    // A family excluded by only one copy passes the cases above when no listed key is in it
    def foreignFamilies(keys: Class[_]): Set[String] = {
      val field = keys.getDeclaredField("FOREIGN_SUFFIX_PREFIXES")
      field.setAccessible(true)
      field.get(null).asInstanceOf[Array[String]].toSet
    }
    assert(foreignFamilies(privateKeys.get) === foreignFamilies(classOf[CudfConfKeys]))
  }
}
