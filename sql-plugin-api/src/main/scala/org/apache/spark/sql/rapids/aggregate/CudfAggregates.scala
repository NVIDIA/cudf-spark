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
import ai.rapids.cudf.{DType, GroupByAggregation, NullPolicy, ReductionAggregation, Scalar}

import org.apache.spark.sql.types._

class CudfCount(override val dataType: DataType) extends CudfAggregate {
  override val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (col: cudf.ColumnVector) => cudf.Scalar.fromInt((col.getRowCount - col.getNullCount).toInt)
  override lazy val groupByAggregate: GroupByAggregation =
    GroupByAggregation.count(NullPolicy.EXCLUDE)
  override val name: String = "CudfCount"
}

class CudfMax(override val dataType: DataType) extends CudfAggregate {
  override lazy val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (col: cudf.ColumnVector) => col.max
  override lazy val groupByAggregate: GroupByAggregation =
    GroupByAggregation.max()
  override val name: String = "CudfMax"
}

/**
 * Check if there is a `true` value in a boolean column.
 * The CUDF any aggregation does not work for reductions or group by aggregations
 * so we use Max as a workaround for this.
 */
object CudfAny {
  def apply(): CudfAggregate = new CudfMax(BooleanType)
}

class CudfMin(override val dataType: DataType) extends CudfAggregate {
  override lazy val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (col: cudf.ColumnVector) => col.min
  override lazy val groupByAggregate: GroupByAggregation =
    GroupByAggregation.min()
  override val name: String = "CudfMin"
}

/**
 * Check if all values in a boolean column are trues.
 * The CUDF all aggregation does not work for reductions or group by aggregations
 * so we use Min as a workaround for this.
 */
object CudfAll {
  def apply(): CudfAggregate = new CudfMin(BooleanType)
}

class CudfCollectList(override val dataType: DataType, nullPolicy: NullPolicy)
    extends CudfAggregate {
  override lazy val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (col: cudf.ColumnVector) => {
      // cuDF reductions return an invalid (null) list scalar when the column has no data
      // (empty or, for EXCLUDE, all-null); produce a valid empty list instead so downstream
      // merges never see a null collect buffer.
      if (col.getRowCount == 0 ||
          (nullPolicy == NullPolicy.EXCLUDE && col.getNullCount == col.getRowCount)) {
        CudfCollectList.emptyListScalar(col)
      } else if (nullPolicy == NullPolicy.INCLUDE && col.getNullCount == col.getRowCount) {
        Scalar.listFromColumnView(col)
      } else {
        col.reduce(ReductionAggregation.collectList(nullPolicy), DType.LIST)
      }
    }
  override lazy val groupByAggregate: GroupByAggregation =
    GroupByAggregation.collectList(nullPolicy)
  override val name: String = "CudfCollectList"
}

object CudfCollectList {
  private[aggregate] def emptyListScalar(col: cudf.ColumnView): cudf.Scalar = {
    if (col.getRowCount == 0) {
      Scalar.listFromColumnView(col)
    } else {
      val slices = col.slice(0, 0)
      try {
        Scalar.listFromColumnView(slices(0))
      } finally {
        slices.foreach(_.close())
      }
    }
  }
}

class CudfMergeLists(override val dataType: DataType) extends CudfAggregate {
  override lazy val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (col: cudf.ColumnVector) => {
      if (col.getRowCount == 0) {
        val child = col.getChildColumnView(0)
        try {
          CudfCollectList.emptyListScalar(child)
        } finally {
          child.close()
        }
      } else {
        col.reduce(ReductionAggregation.mergeLists(), DType.LIST)
      }
    }
  override lazy val groupByAggregate: GroupByAggregation =
    GroupByAggregation.mergeLists()
  override val name: String = "CudfMergeLists"
}

class CudfNthLikeAggregate(opName: String, override val dataType: DataType, offset: Int,
    includeNulls: NullPolicy) extends CudfAggregate {

  override val name = includeNulls match {
    case NullPolicy.INCLUDE => opName + "IncludeNulls"
    case NullPolicy.EXCLUDE => opName + "ExcludeNulls"
  }

  override lazy val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (col: cudf.ColumnVector) => col.reduce(ReductionAggregation.nth(offset, includeNulls))

  override lazy val groupByAggregate: GroupByAggregation = {
    GroupByAggregation.nth(offset, includeNulls)
  }
}

object CudfNthLikeAggregate {
  private[aggregate] final val IGNORE_NULLS_SUFFIX = " ignore nulls"
  def newFirstExcludeNulls(dataType: DataType): CudfAggregate =
    new CudfNthLikeAggregate("CudfFirst", dataType, 0, NullPolicy.EXCLUDE)

  def newFirstIncludeNulls(dataType: DataType): CudfAggregate =
    new CudfNthLikeAggregate("CudfFirst", dataType, 0, NullPolicy.INCLUDE)

  def newLastExcludeNulls(dataType: DataType): CudfAggregate =
    new CudfNthLikeAggregate("CudfLast", dataType, -1, NullPolicy.EXCLUDE)

  def newLastIncludeNulls(dataType: DataType): CudfAggregate =
    new CudfNthLikeAggregate("CudfLast", dataType, -1, NullPolicy.INCLUDE)
}

object CudfMaxMinBy {
  val KEY_ORDERING: String = "_key_ordering"
  val KEY_VALUE: String = "_key_value"
}

class CudfBitAndAgg(override val dataType: DataType) extends CudfAggregate {
  override lazy val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (col: cudf.ColumnVector) => col.reduce(ReductionAggregation.bitAnd())
  override lazy val groupByAggregate: GroupByAggregation = GroupByAggregation.bitAnd()
  override val name: String = "CudfBitAndAgg"
}

class CudfBitOrAgg(override val dataType: DataType) extends CudfAggregate {
  override lazy val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (col: cudf.ColumnVector) => col.reduce(ReductionAggregation.bitOr())
  override lazy val groupByAggregate: GroupByAggregation = GroupByAggregation.bitOr()
  override val name: String = "CudfBitOrAgg"
}

class CudfBitXorAgg(override val dataType: DataType) extends CudfAggregate {
  override lazy val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (col: cudf.ColumnVector) => col.reduce(ReductionAggregation.bitXor())
  override lazy val groupByAggregate: GroupByAggregation = GroupByAggregation.bitXor()
  override val name: String = "CudfBitXorAgg"
}
