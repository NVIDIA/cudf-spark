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
{"spark":["353"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.shims

import com.nvidia.spark.rapids._

import org.apache.spark.sql.catalyst.expressions.{Acosh, Asinh, Expression, Literal}
import org.apache.spark.sql.rapids.{GpuAcoshImproved, GpuAsinhImproved}

object SparkShimImpl extends Spark350PlusNonDBShims {
  override def getExprs: Map[Class[_ <: Expression], ExprRule[_ <: Expression]] = {
    // Dataproc backported the stable formulas without changing the Spark version.
    // Probe each Catalyst expression independently when building the rule map.
    val overrides = Map.newBuilder[Class[_ <: Expression], ExprRule[_ <: Expression]]

    // The original acosh formula overflows when squaring a large input.
    if (java.lang.Double.isFinite(Acosh(Literal(1e200)).eval().asInstanceOf[Double])) {
      overrides += classOf[Acosh] -> GpuOverrides.expr[Acosh](
        "Inverse hyperbolic cosine",
        ExprChecks.mathUnaryWithAst,
        (a, conf, p, r) => new UnaryAstExprMeta[Acosh](a, conf, p, r) {
          override def convertToGpu(child: Expression): GpuExpression = GpuAcoshImproved(child)
        })
    }

    // The original asinh formula loses the small difference in x + sqrt(x*x + 1).
    if (java.lang.Double.isFinite(Asinh(Literal(-1e10)).eval().asInstanceOf[Double])) {
      overrides += classOf[Asinh] -> GpuOverrides.expr[Asinh](
        "Inverse hyperbolic sine",
        ExprChecks.mathUnaryWithAst,
        (a, conf, p, r) => new UnaryAstExprMeta[Asinh](a, conf, p, r) {
          override def convertToGpu(child: Expression): GpuExpression = GpuAsinhImproved(child)
        })
    }
    super.getExprs ++ overrides.result()
  }
}
