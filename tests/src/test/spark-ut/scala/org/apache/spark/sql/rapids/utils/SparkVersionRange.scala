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

import com.nvidia.spark.rapids.{ClouderaShimVersion, DatabricksShimVersion,
  ShimLoader, SparkShimVersion}

/** Semantic Spark version used by version-scoped test conditions. */
final case class SparkSemVer(major: Int, minor: Int, patch: Int)
    extends Ordered[SparkSemVer] {
  override def compare(that: SparkSemVer): Int = {
    val majorOrder = Integer.compare(major, that.major)
    if (majorOrder != 0) {
      majorOrder
    } else {
      val minorOrder = Integer.compare(minor, that.minor)
      if (minorOrder != 0) {
        minorOrder
      } else {
        Integer.compare(patch, that.patch)
      }
    }
  }
}

/** A composable predicate over Spark versions or runtime conditions. */
sealed trait SparkVersionCondition {
  def matches(version: SparkSemVer): Boolean

  def matchesCurrent: Boolean = matches(SparkVersionRange.current)

  def &&(other: SparkVersionCondition): SparkVersionCondition =
    SparkVersionCondition.And(this, other)

  def ||(other: SparkVersionCondition): SparkVersionCondition =
    SparkVersionCondition.Or(this, other)

  def unary_! : SparkVersionCondition = SparkVersionCondition.Not(this)
}

object SparkVersionCondition {
  case object All extends SparkVersionCondition {
    override def matches(version: SparkSemVer): Boolean = true
  }

  final case class Since(minimum: SparkSemVer) extends SparkVersionCondition {
    override def matches(version: SparkSemVer): Boolean = version >= minimum
  }

  final case class Before(maximum: SparkSemVer) extends SparkVersionCondition {
    override def matches(version: SparkSemVer): Boolean = version < maximum
  }

  final case class Between(lower: SparkSemVer, upper: SparkSemVer)
      extends SparkVersionCondition {
    override def matches(version: SparkSemVer): Boolean =
      version >= lower && version <= upper
  }

  final case class Only(version: SparkSemVer) extends SparkVersionCondition {
    override def matches(candidate: SparkSemVer): Boolean = candidate == version
  }

  final case class InMinor(major: Int, minor: Int) extends SparkVersionCondition {
    override def matches(version: SparkSemVer): Boolean =
      version.major == major && version.minor == minor
  }

  final case class When(condition: () => Boolean) extends SparkVersionCondition {
    override def matches(version: SparkSemVer): Boolean = condition()
  }

  final case class And(left: SparkVersionCondition, right: SparkVersionCondition)
      extends SparkVersionCondition {
    override def matches(version: SparkSemVer): Boolean =
      left.matches(version) && right.matches(version)
  }

  final case class Or(left: SparkVersionCondition, right: SparkVersionCondition)
      extends SparkVersionCondition {
    override def matches(version: SparkSemVer): Boolean =
      left.matches(version) || right.matches(version)
  }

  final case class Not(inner: SparkVersionCondition) extends SparkVersionCondition {
    override def matches(version: SparkSemVer): Boolean = !inner.matches(version)
  }
}

/** Factory and current-version accessor for Spark version conditions. */
object SparkVersionRange {
  val current: SparkSemVer = ShimLoader.getShimVersion match {
    case SparkShimVersion(major, minor, patch) => SparkSemVer(major, minor, patch)
    case DatabricksShimVersion(major, minor, patch, _) =>
      SparkSemVer(major, minor, patch)
    case ClouderaShimVersion(major, minor, patch, _) =>
      SparkSemVer(major, minor, patch)
  }

  val all: SparkVersionCondition = SparkVersionCondition.All

  def since(major: Int, minor: Int, patch: Int = 0): SparkVersionCondition =
    SparkVersionCondition.Since(SparkSemVer(major, minor, patch))

  def before(major: Int, minor: Int, patch: Int = 0): SparkVersionCondition =
    SparkVersionCondition.Before(SparkSemVer(major, minor, patch))

  def between(minimum: (Int, Int, Int), maximum: (Int, Int, Int))
      : SparkVersionCondition = {
    SparkVersionCondition.Between(
      SparkSemVer(minimum._1, minimum._2, minimum._3),
      SparkSemVer(maximum._1, maximum._2, maximum._3))
  }

  def only(major: Int, minor: Int, patch: Int = 0): SparkVersionCondition =
    SparkVersionCondition.Only(SparkSemVer(major, minor, patch))

  def inMinor(major: Int, minor: Int): SparkVersionCondition =
    SparkVersionCondition.InMinor(major, minor)

  def `when`(condition: => Boolean): SparkVersionCondition =
    SparkVersionCondition.When(() => condition)
}
