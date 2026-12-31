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

import scala.collection.mutable.ArrayBuffer

import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.expressions.{Expression, NamedExpression}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.catalyst.expressions.{GpuCombinable, GpuEquivalentExpressions}

private[rapids] object GpuNativeExpressionPlanner extends Logging {
  def isNativeEnabledFor(expr: GpuExpression, conf: RapidsConf): Boolean =
    conf.isNativeExpressionEnabled(expr.getClass.getSimpleName)

  private[rapids] def formatSelectionExplanation(
      exprs: Seq[Expression], conf: RapidsConf): (Seq[Expression], String) =
    if (!conf.isNativeExpressionsEnabled) (exprs, "")
    else {
      val explainOn = if (conf.isConfExplicitlySet(RapidsConf.EXPLAIN.key)) conf.shouldExplain
        else RapidsConf.shouldExplain(RapidsConf.EXPLAIN.get(SQLConf.get))
      val details = if (explainOn) Some(ArrayBuffer.empty[String]) else None
      def rewrite(expr: Expression): Expression = expr match {
        case n: GpuNativeExpression => n
        case other => other.mapChildren(rewrite) match {
          case g: GpuExpression if g.selfSupportsNative && isNativeEnabledFor(g, conf) =>
            details.foreach(_ += s"  * <${g.getClass.getSimpleName}> $g -> native cudf_spark_lib")
            g.convertToNative()
          case g: GpuExpression =>
            (if (g.selfSupportsNative) {
              Some(s"${RapidsConf.ENABLE_NATIVE_EXPR_PREFIX}${g.getClass.getSimpleName}=false")
            } else g.nativeFallbackReason).foreach(r =>
              details.foreach(_ += s"  ! <${g.getClass.getSimpleName}> $g stayed on legacy: $r"))
            g
          case nonGpu => nonGpu
        }
      }
      (exprs.map(rewrite).toList,
        details.map(_.distinct).filter(_.nonEmpty).map(_.mkString("", "\n", "\n")).getOrElse(""))
    }

  private def wrapAll(exprs: Seq[Expression], conf: RapidsConf): Seq[Expression] = {
    val (rewritten, explain) = formatSelectionExplanation(exprs, conf)
    if (explain.nonEmpty) logWarning(s"NATIVE EXPRESSION SELECTION\n$explain")
    rewritten
  }

  def wrapExpression(expr: Expression, conf: RapidsConf): Expression = wrapAll(Seq(expr), conf).head

  def wrapGenerator(gen: GpuGenerator, conf: RapidsConf): GpuGenerator =
    wrapExpression(gen, conf).asInstanceOf[GpuGenerator]

  def wrapProjectList(exprs: List[NamedExpression], conf: RapidsConf): List[NamedExpression] =
    if (!conf.isNativeExpressionsEnabled) exprs
    else {
      val ok: GpuCombinable => Boolean = c => c.selfSupportsNative && isNativeEnabledFor(c, conf)
      val combined = if (conf.isTieredProjectEnabled && conf.isCombinedExpressionsEnabled &&
          exprs.exists(_.exists { case c: GpuCombinable => ok(c); case _ => false })) {
        GpuEquivalentExpressions.replaceMultiExpressions(exprs, SQLConf.get, ok)
      } else exprs
      wrapAll(combined, conf).map(_.asInstanceOf[NamedExpression]).toList
    }
}
