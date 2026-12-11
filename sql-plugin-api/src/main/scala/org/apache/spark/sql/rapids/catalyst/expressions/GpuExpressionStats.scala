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

package org.apache.spark.sql.rapids.catalyst.expressions

import org.apache.spark.sql.catalyst.expressions.Expression

trait GpuExpressionCombiner {
  /**
   * Get a hash code that can be used to find other ExpressionCombiner instances
   * that could be combined together.
   */
  def hashCode: Int

  /**
   * Check to see if this ExpressionCombiner could be combined with another one.
   */
  def equals(o: Any): Boolean

  /**
   * Add another expression to this combiner. Note that equals must have returned true
   * already.
   */
  def addExpression(e: Expression): Unit

  /**
   * For a specific expression return a multi-expression that can be used to replace it.
   * Note that deduplication of these will happen as a part of tiered project.
   * @param e the expression to be replaced
   * @return the replacement expression, if one is available. It is possible for
   *         an expression to use the same combiner, but not be added to the combiner
   *         for numerous reasons. When this happens a None will be returned and
   *         the expression should not be replaced.
   */
  def getReplacementExpression(e: Expression): Option[Expression]

  /**
   * Get the number of expressions that can be combined (excluding duplicates)
   */
  def useCount: Int
}

/**
 * Wrapper around an Expression that provides semantic equality.
 */
case class GpuExpressionEquals(e: Expression) {
  override def equals(o: Any): Boolean = o match {
    case other: GpuExpressionEquals => e.semanticEquals(other.e)
    case _ => false
  }

  override def hashCode: Int = e.semanticHash()
}

/**
 * A wrapper in place of using Seq[Expression] to record a group of equivalent expressions.
 *
 * This saves a lot of memory when there are a lot of expressions in a same equivalence group.
 * Instead of appending to a mutable list/buffer of Expressions, just update the "flattened"
 * useCount in this wrapper in-place.
 */
class GpuExpressionStats(val expr: Expression) {
  var useCount: Int = 1
  // This is used to do a fast pre-check for child-parent relationship. For example, expr1 can
  // only be a parent of expr2 if expr1.height is larger than expr2.height.
  lazy val height: Int = getHeight(expr)

  private def getHeight(tree: Expression): Int = {
    tree.children.map(getHeight).reduceOption(_ max _).getOrElse(0) + 1
  }
}
