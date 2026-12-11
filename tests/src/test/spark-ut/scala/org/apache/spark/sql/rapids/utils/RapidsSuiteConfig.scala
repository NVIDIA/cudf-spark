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

/*** spark-rapids-shim-json-lines
{"minSpark":"330","ossOnly":true}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.utils

import org.apache.spark.sql.rapids.utils.RapidsTestConstants.RAPIDS_TEST

/** Why a test or test group is excluded from a suite run. */
sealed trait ExcludeReason
final case class KNOWN_ISSUE(reason: String) extends ExcludeReason
final case class ADJUST_UT(reason: String) extends ExcludeReason
final case class WONT_FIX_ISSUE(reason: String) extends ExcludeReason

/** How an exclusion or inclusion pattern is matched against a test name. */
sealed trait TestMatchMode
object TestMatchMode {
  case object Exact extends TestMatchMode
  case object Prefix extends TestMatchMode
  case object Suffix extends TestMatchMode
}

/**
 * A version-scoped pattern controlling whether a test runs.
 *
 * When `rapidsTestOnly` is true the pattern is matched against the test name
 * with the `RAPIDS_TEST` prefix removed, and only `Rapids - ` tests are
 * eligible; plain inherited test names never match.
 */
final case class TestExclusion(
    pattern: String,
    reason: ExcludeReason,
    versions: SparkVersionCondition = SparkVersionRange.all,
    mode: TestMatchMode = TestMatchMode.Exact,
    rapidsTestOnly: Boolean = false) {

  def isActive(version: SparkSemVer): Boolean = versions.matches(version)

  def matchesTest(testName: String): Boolean = {
    if (rapidsTestOnly && !testName.startsWith(RAPIDS_TEST)) {
      return false
    }
    val candidate =
      if (rapidsTestOnly) testName.substring(RAPIDS_TEST.length) else testName
    mode match {
      case TestMatchMode.Exact => candidate == pattern
      case TestMatchMode.Prefix => candidate.startsWith(pattern)
      case TestMatchMode.Suffix => candidate.endsWith(pattern)
    }
  }
}

/** Per-suite run policy: GPU strictness plus version-scoped in/exclusions. */
final case class RapidsSuiteConfig(
    strictGpuValidation: Boolean = true,
    exclusions: Seq[TestExclusion] = Seq.empty,
    inclusions: Seq[TestExclusion] = Seq.empty,
    useLegacyRegistry: Boolean = false) {

  def shouldRun(
      testName: String,
      version: SparkSemVer = SparkVersionRange.current): Boolean = {
    shouldRunWithMatch(testName, version)._1
  }

  /**
   * Evaluate `testName` and report the index of the active exclusion that
   * matched, so suites can audit exclusions that never fired.
   */
  def shouldRunWithMatch(
      testName: String,
      version: SparkSemVer): (Boolean, Option[Int]) = {
    val activeExclusions = exclusions.zipWithIndex.filter {
      case (exclusion, _) => exclusion.isActive(version)
    }
    val activeInclusions = inclusions.filter(_.isActive(version))
    if (activeInclusions.nonEmpty && activeExclusions.nonEmpty) {
      throw new IllegalStateException(
        s"Cannot combine active inclusions and exclusions for test $testName")
    }
    if (activeInclusions.nonEmpty) {
      (activeInclusions.exists(_.matchesTest(testName)), None)
    } else {
      activeExclusions.collectFirst {
        case (exclusion, index) if exclusion.matchesTest(testName) =>
          (false, Some(index))
      }.getOrElse((true, None))
    }
  }
}

object RapidsSuiteConfig {
  val legacy: RapidsSuiteConfig = RapidsSuiteConfig(useLegacyRegistry = true)

  val strictDefault: RapidsSuiteConfig = RapidsSuiteConfig()

  def KNOWN_ISSUE(reason: String): ExcludeReason = new KNOWN_ISSUE(reason)

  def ADJUST_UT(reason: String): ExcludeReason = new ADJUST_UT(reason)

  def WONT_FIX_ISSUE(reason: String): ExcludeReason = new WONT_FIX_ISSUE(reason)

  def exclude(
      pattern: String,
      reason: ExcludeReason,
      versions: SparkVersionCondition = SparkVersionRange.all,
      mode: TestMatchMode = TestMatchMode.Exact,
      rapidsTestOnly: Boolean = false): TestExclusion = {
    TestExclusion(pattern, reason, versions, mode, rapidsTestOnly)
  }

  def excludeByPrefix(
      prefix: String,
      reason: ExcludeReason,
      versions: SparkVersionCondition = SparkVersionRange.all,
      rapidsTestOnly: Boolean = false): TestExclusion = {
    exclude(prefix, reason, versions, TestMatchMode.Prefix, rapidsTestOnly)
  }

  def excludeBySuffix(
      suffix: String,
      reason: ExcludeReason,
      versions: SparkVersionCondition = SparkVersionRange.all,
      rapidsTestOnly: Boolean = false): TestExclusion = {
    exclude(suffix, reason, versions, TestMatchMode.Suffix, rapidsTestOnly)
  }

  def excludeRapidsTest(
      name: String,
      reason: ExcludeReason,
      versions: SparkVersionCondition = SparkVersionRange.all): TestExclusion = {
    exclude(name, reason, versions, TestMatchMode.Exact, rapidsTestOnly = true)
  }

  def include(
      pattern: String,
      versions: SparkVersionCondition = SparkVersionRange.all,
      mode: TestMatchMode = TestMatchMode.Exact,
      rapidsTestOnly: Boolean = false): TestExclusion = {
    TestExclusion(pattern, ADJUST_UT("Included"), versions, mode, rapidsTestOnly)
  }
}
