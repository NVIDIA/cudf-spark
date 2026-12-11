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

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.rapids.utils.RapidsSuiteConfig._
import org.apache.spark.sql.rapids.utils.RapidsTestConstants.RAPIDS_TEST

/** Self-contained checks for the decentralized suite configuration framework. */
class RapidsCrossVersionFrameworkSuite extends AnyFunSuite with RapidsTestsBaseTrait {

  override protected def suiteConfig: RapidsSuiteConfig = RapidsSuiteConfig(
    strictGpuValidation = false,
    exclusions = Seq(
      exclude("Flatten", ADJUST_UT("order-sensitive on GPU")),
      exclude("Stale exclusion", KNOWN_ISSUE("never matches a registered test"))))

  private val v330 = SparkSemVer(3, 3, 0)
  private val v340 = SparkSemVer(3, 4, 0)
  private val v350 = SparkSemVer(3, 5, 0)
  private val v400 = SparkSemVer(4, 0, 0)
  private val v420 = SparkSemVer(4, 2, 0)
  private val v421 = SparkSemVer(4, 2, 1)
  private val v500 = SparkSemVer(5, 0, 0)

  test("SparkSemVer orders versions numerically") {
    assert(v330 < v340)
    assert(v340 < v350)
    assert(v350 < v400)
    assert(v400 < v420)
    assert(v420 < v421)
    assert(v421 < v500)
    assert(v420 == SparkSemVer(4, 2, 0))
    assert(v420.compare(v421) < 0)
    assert(SparkSemVer(3, 10, 0) > v350)
  }

  test("SparkVersionRange factories build expected conditions") {
    assert(SparkVersionRange.all.matches(v330))
    assert(SparkVersionRange.all.matches(v500))
    assert(SparkVersionRange.since(3, 4, 0).matches(v340))
    assert(!SparkVersionRange.since(3, 4, 0).matches(v330))
    assert(SparkVersionRange.since(3, 4).matches(v340))
    assert(SparkVersionRange.before(4, 0, 0).matches(v350))
    assert(!SparkVersionRange.before(4, 0, 0).matches(v400))
    assert(SparkVersionRange.between((3, 4, 0), (4, 0, 0)).matches(v350))
    assert(!SparkVersionRange.between((3, 4, 0), (4, 0, 0)).matches(v330))
    assert(!SparkVersionRange.between((3, 4, 0), (4, 0, 0)).matches(v420))
    assert(SparkVersionRange.only(4, 2, 0).matches(v420))
    assert(!SparkVersionRange.only(4, 2, 0).matches(v421))
    assert(SparkVersionRange.inMinor(3, 4).matches(v340))
    assert(!SparkVersionRange.inMinor(3, 4).matches(v350))
    assert(SparkVersionRange.inMinor(4, 2).matches(v421))
  }

  test("SparkVersionCondition composes with && || and !") {
    val spark34to40 = SparkVersionRange.since(3, 4, 0) &&
      SparkVersionRange.before(4, 1, 0)
    assert(spark34to40.matches(v340))
    assert(spark34to40.matches(v400))
    assert(!spark34to40.matches(v330))
    assert(!spark34to40.matches(v421))
    val spark3or5 = SparkVersionRange.inMinor(3, 3) || SparkVersionRange.inMinor(5, 0)
    assert(spark3or5.matches(v330))
    assert(spark3or5.matches(v500))
    assert(!spark3or5.matches(v420))
    val notSpark4 = !SparkVersionRange.since(4, 0, 0)
    assert(notSpark4.matches(v350))
    assert(!notSpark4.matches(v420))
    var evaluated = 0
    val eager = SparkVersionRange.`when`({ evaluated += 1; true })
    assert(eager.matches(v330))
    assert(eager.matches(v500))
    assert(evaluated == 2)
    var flag = false
    val lazyCondition = SparkVersionRange.`when`(flag)
    assert(!lazyCondition.matches(v330))
    flag = true
    assert(lazyCondition.matches(v330))
  }

  test("TestExclusion matches exact prefix and suffix patterns") {
    val exact = TestExclusion("Flatten", ADJUST_UT("reason"))
    assert(exact.isActive(v330))
    assert(exact.isActive(v500))
    assert(exact.matchesTest("Flatten"))
    assert(!exact.matchesTest("Flattened"))
    assert(!exact.matchesTest(RAPIDS_TEST + "Flatten"))

    val prefix = TestExclusion("MapFromEntries", WONT_FIX_ISSUE("reason"),
      mode = TestMatchMode.Prefix)
    assert(prefix.matchesTest("MapFromEntries - mixed"))
    assert(!prefix.matchesTest("Other MapFromEntries"))

    val suffix = TestExclusion("Suite", KNOWN_ISSUE("reason"),
      mode = TestMatchMode.Suffix)
    assert(suffix.matchesTest("Rapids SQL Suite"))
    assert(!suffix.matchesTest("Suite Runner"))
  }

  test("TestExclusion respects version conditions and rapidsTestOnly") {
    val versioned = TestExclusion("Shuffle", ADJUST_UT("reason"),
      versions = SparkVersionRange.since(3, 4, 0))
    assert(!versioned.isActive(v330))
    assert(versioned.isActive(v340))
    assert(versioned.isActive(v420))

    val rapidsOnly = TestExclusion("Array Intersect", ADJUST_UT("reason"),
      rapidsTestOnly = true)
    assert(rapidsOnly.matchesTest(RAPIDS_TEST + "Array Intersect"))
    assert(!rapidsOnly.matchesTest("Array Intersect"))
    assert(!rapidsOnly.matchesTest("Other - Array Intersect"))

    val rapidsPrefix = TestExclusion("Map", ADJUST_UT("reason"),
      mode = TestMatchMode.Prefix, rapidsTestOnly = true)
    assert(rapidsPrefix.matchesTest(RAPIDS_TEST + "Map From Entries"))
    assert(!rapidsPrefix.matchesTest("Map From Entries"))
  }

  test("RapidsSuiteConfig runs everything by default") {
    val config = RapidsSuiteConfig()
    assert(config.strictGpuValidation)
    assert(!config.useLegacyRegistry)
    assert(config.shouldRun("anything", v330))
    assert(config.shouldRun("anything", v420))
    assert(config.shouldRunWithMatch("anything", v420) == ((true, None)))
  }

  test("RapidsSuiteConfig exclusions ignore matching tests and report index") {
    val config = RapidsSuiteConfig(strictGpuValidation = false, exclusions = Seq(
      exclude("Flatten", ADJUST_UT("flatten issue")),
      excludeByPrefix("MapFromEntries", WONT_FIX_ISSUE("map issue")),
      excludeRapidsTest("Shuffle", KNOWN_ISSUE("shuffle issue")),
      excludeBySuffix("Legacy", KNOWN_ISSUE("suffix issue"))))
    assert(!config.strictGpuValidation)
    assert(config.shouldRun("Size", v330))
    assert(!config.shouldRun("Flatten", v330))
    assert(!config.shouldRun("MapFromEntries - null handling", v420))
    assert(!config.shouldRun(RAPIDS_TEST + "Shuffle", v420))
    assert(config.shouldRun("Shuffle", v420))
    assert(!config.shouldRun("Old Suite Legacy", v420))
    assert(config.shouldRunWithMatch("Flatten", v420) == ((false, Some(0))))
    assert(config.shouldRunWithMatch("MapFromEntries - x", v420) == ((false, Some(1))))
    assert(config.shouldRunWithMatch("Size", v420) == ((true, None)))
  }

  test("RapidsSuiteConfig version-scoped exclusions only apply in range") {
    val config = RapidsSuiteConfig(exclusions = Seq(
      exclude("NewBehavior", KNOWN_ISSUE("new on 4.x"),
        versions = SparkVersionRange.since(4, 0, 0))))
    assert(config.shouldRun("NewBehavior", v350))
    assert(!config.shouldRun("NewBehavior", v400))
    assert(!config.shouldRun("NewBehavior", v421))
    assert(config.shouldRunWithMatch("NewBehavior", v350) == ((true, None)))
    assert(config.shouldRunWithMatch("NewBehavior", v500) == ((false, Some(0))))
  }

  test("RapidsSuiteConfig inclusions restrict runs to matching tests") {
    val config = RapidsSuiteConfig(inclusions = Seq(
      include("Kept"),
      include("Group", mode = TestMatchMode.Prefix)))
    assert(config.shouldRun("Kept", v420))
    assert(config.shouldRun("Group A", v420))
    assert(!config.shouldRun("Dropped", v420))
    assert(config.shouldRunWithMatch("Dropped", v420) == ((false, None)))
  }

  test("RapidsSuiteConfig rejects conflicts only when both sides are active") {
    val conflicting = RapidsSuiteConfig(
      exclusions = Seq(exclude("A", KNOWN_ISSUE("e"))),
      inclusions = Seq(include("B")))
    val error = intercept[IllegalStateException] {
      conflicting.shouldRun("A", v420)
    }
    assert(error.getMessage.contains("inclusions and exclusions"))

    val versionedConflict = RapidsSuiteConfig(
      exclusions = Seq(exclude("A", KNOWN_ISSUE("e"),
        versions = SparkVersionRange.since(4, 0, 0))),
      inclusions = Seq(include("B",
        versions = SparkVersionRange.before(4, 0, 0))))
    // The two sides are never active on the same version, so no conflict fires.
    assert(!versionedConflict.shouldRun("A", v350))
    assert(versionedConflict.shouldRun("B", v350))
    assert(!versionedConflict.shouldRun("A", v400))
    assert(versionedConflict.shouldRun("B", v400))
  }

  test("RapidsSuiteConfig helpers expose legacy and strict defaults") {
    assert(RapidsSuiteConfig.legacy.useLegacyRegistry)
    assert(RapidsSuiteConfig.strictDefault.strictGpuValidation)
    assert(!RapidsSuiteConfig.strictDefault.useLegacyRegistry)
    assert(RapidsSuiteConfig.strictDefault.exclusions.isEmpty)
    assert(RapidsSuiteConfig.strictDefault.inclusions.isEmpty)
  }

  test("exclude reason constructors produce typed reasons") {
    assert(KNOWN_ISSUE("k").isInstanceOf[ExcludeReason])
    assert(ADJUST_UT("a").isInstanceOf[ExcludeReason])
    assert(WONT_FIX_ISSUE("w").isInstanceOf[ExcludeReason])
    assert(KNOWN_ISSUE("k").toString == "KNOWN_ISSUE(k)")
  }

  test("trait shouldRun uses suiteConfig and audits unmatched exclusions") {
    assert(!effectiveStrictGpuValidation)
    assert(!shouldRun("Flatten"))
    assert(shouldRun("Unrelated test"))
    val unmatched = unmatchedActiveExclusions()
    assert(unmatched.size == 1)
    assert(unmatched.head.pattern == "Stale exclusion")
  }

  test("BackendTestSettings.instanceOption exists only for registry targets") {
    val hasRegistry = scala.util.Try(
      Class.forName("org.apache.spark.sql.rapids.utils.RapidsTestSettings")).isSuccess
    assert(BackendTestSettings.instanceOption.isDefined == hasRegistry)
    assert(BackendTestSettings.strictGpuValidation ==
      BackendTestSettings.instanceOption.exists(_.strictGpuValidation))
  }
}
