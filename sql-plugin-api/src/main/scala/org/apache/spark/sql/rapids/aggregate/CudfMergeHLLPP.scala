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

package org.apache.spark.sql.rapids.aggregate

import ai.rapids.cudf
import ai.rapids.cudf.{DType, GroupByAggregation, ReductionAggregation}
import com.nvidia.spark.rapids.jni.HyperLogLogPlusPlusHostUDF
import com.nvidia.spark.rapids.jni.HyperLogLogPlusPlusHostUDF.AggregationType

import org.apache.spark.sql.types._

case class CudfMergeHLLPP(override val dataType: DataType,
    precision: Int)
  extends CudfAggregate {
  override lazy val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (input: cudf.ColumnVector) => {
      val hll = new HyperLogLogPlusPlusHostUDF(AggregationType.ReductionMerge, precision)
      input.reduce(ReductionAggregation.hostUDF(hll), DType.STRUCT)
    }

  override lazy val groupByAggregate: GroupByAggregation = {
    val hll = new HyperLogLogPlusPlusHostUDF(AggregationType.GroupByMerge, precision)
    GroupByAggregation.hostUDF(hll)
  }

  override val name: String = "CudfMergeHyperLogLogPlusPlus"
}
