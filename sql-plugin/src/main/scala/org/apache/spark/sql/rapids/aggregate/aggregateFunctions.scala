/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION.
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

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf
import ai.rapids.cudf.{Aggregation128Utils, BinaryOp, ColumnVector, ColumnView, DType, GroupByAggregation, GroupByScanAggregation, NaNEquality, NullEquality, NullPolicy, ReductionAggregation, ReplacePolicy, RollingAggregation, RollingAggregationOnColumn, Scalar, ScanAggregation}
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.jni.Aggregation64Utils
import com.nvidia.spark.rapids.shims.{GpuDeterministicFirstLastCollectShim, ShimExpression,
  TypeUtilsShims}
import com.nvidia.spark.rapids.window._

import org.apache.spark.sql.catalyst.analysis.TypeCheckResult
import org.apache.spark.sql.catalyst.analysis.TypeCheckResult.TypeCheckSuccess
import org.apache.spark.sql.catalyst.expressions.{AttributeReference, Expression, ImplicitCastInputTypes, Literal}
import org.apache.spark.sql.catalyst.trees.{CurrentOrigin, Origin}
import org.apache.spark.sql.catalyst.util.{GenericArrayData, TypeUtils}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids._
import org.apache.spark.sql.rapids.shims.RapidsErrorUtils
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch

class CudfCount(override val dataType: DataType) extends CudfAggregate {
  override val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (col: cudf.ColumnVector) => cudf.Scalar.fromInt((col.getRowCount - col.getNullCount).toInt)
  override lazy val groupByAggregate: GroupByAggregation =
    GroupByAggregation.count(NullPolicy.EXCLUDE)
  override val name: String = "CudfCount"
}

class CudfSum(override val dataType: DataType) extends CudfAggregate {
  @transient lazy val rapidsSumType: DType = GpuColumnVector.getNonNestedRapidsType(dataType)

  override val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (col: cudf.ColumnVector) => col.sum(rapidsSumType)

  override lazy val groupByAggregate: GroupByAggregation =
    GroupByAggregation.sum()

  override val name: String = "CudfSum"
}

object CudfSumOverflow {
  val SUM_CHILD_INDEX: Int = 0
  val OVERFLOW_CHILD_INDEX: Int = 1
  val NUM_STRUCT_CHILDREN: Int = 2

  def structType(valueType: DataType): StructType = StructType(Seq(
    StructField("sum", valueType, nullable = true),
    StructField("overflow", BooleanType, nullable = true)))

  def assertStructLayout(structCol: ColumnVector): Unit = {
    assert(structCol.getType == DType.STRUCT && structCol.getNumChildren == NUM_STRUCT_CHILDREN,
      s"Expected $NUM_STRUCT_CHILDREN-child STRUCT from CudfSumOverflow, " +
        s"got ${structCol.getType} with ${structCol.getNumChildren} children")
  }
}

/**
 * Native libcudf SUM_OVERFLOW aggregation returning a struct `{sum: T, overflow: BOOL8}`.
 * Supported by Hash GroupBy, Sort GroupBy, and Ungrouped Reduction for signed integers and
 * decimals.
 */
class CudfSumOverflow(val valueType: DataType) extends CudfAggregate {
  private val isForDecimal: Boolean = valueType match {
    case dt: DecimalType if dt.precision > DType.DECIMAL64_MAX_PRECISION => true
    case LongType => false
    case other => throw new IllegalArgumentException(s"$other is not supported by CudfSumOverflow")
  }

  @transient
  private lazy val cudfValueType: DType = valueType match {
    case dt: DecimalType => DecimalUtil.createCudfDecimal(dt)
    case LongType => DType.INT64
    case other => throw new IllegalArgumentException(s"$other is not supported by CudfSumOverflow")
  }

  override val dataType: DataType = CudfSumOverflow.structType(valueType)

  override val reductionAggregate: ColumnVector => Scalar =
    (col: ColumnVector) => col.reduce(ReductionAggregation.sumOverflow(), DType.STRUCT)

  override lazy val groupByAggregate: GroupByAggregation =
    GroupByAggregation.sumOverflow()

  override def supportsReAggregation: Boolean = false

  /** Number of 32-bit radix chunks needed for lossless split-retry re-aggregation. */
  val numSplitChunks: Int = if (isForDecimal) 4 else 2

  /**
   * Extracts 32-bit chunks from a pre-processed input column so split-and-retry OOM halves can
   * accumulate exact 64-bit partial limb sums and preserve cross-half cancellation before overflow
   * detection.
   */
  def extractSplitChunks(input: ColumnVector): Seq[ColumnVector] = {
    closeOnExcept(new ArrayBuffer[ColumnVector](numSplitChunks)) { chunks =>
      (0 until numSplitChunks).foreach { idx =>
        val chunkType = if (idx < numSplitChunks - 1) DType.UINT32 else DType.INT32
        val chunk = if (isForDecimal) {
          Aggregation128Utils.extractInt32Chunk(input, chunkType, idx)
        } else {
          Aggregation64Utils.extractInt32Chunk(input, chunkType, idx)
        }
        chunks += chunk
      }
      chunks.toSeq
    }
  }

  /**
   * Reassembles summed 64-bit chunks into the `{sum: T, overflow: BOOL8}` struct layout produced
   * by native `SUM_OVERFLOW`. All-null groups have NULL `sum` and `overflow` children, matching
   * the null contract handled by `GpuExtractSumOverflow` and `GpuIsSumOverflowEmpty`.
   */
  def combineSplitChunks(summedChunks: Seq[ColumnVector]): ColumnVector = {
    require(summedChunks.length == numSplitChunks,
      s"Expected $numSplitChunks summed chunks, got ${summedChunks.length}")
    withResource(new cudf.Table(summedChunks: _*)) { chunkTable =>
      val combined = if (isForDecimal) {
        Aggregation128Utils.combineInt64SumChunks(chunkTable, cudfValueType)
      } else {
        Aggregation64Utils.combineInt64SumChunks(chunkTable, cudfValueType)
      }
      withResource(combined) { _ =>
        assert(combined.getNumberOfColumns == 2)
        // combineInt64SumChunks returns (overflow: BOOL8, sum: T); CudfSumOverflow layout is
        // STRUCT<sum: T, overflow: BOOL8>.
        ColumnVector.makeStruct(combined.getColumn(1), combined.getColumn(0))
      }
    }
  }

  override val name: String = "CudfSumOverflow"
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
    (col: cudf.ColumnVector) => col.reduce(ReductionAggregation.collectList(nullPolicy), DType.LIST)
  override lazy val groupByAggregate: GroupByAggregation =
    GroupByAggregation.collectList(nullPolicy)
  override val name: String = "CudfCollectList"
}

class CudfMergeLists(override val dataType: DataType) extends CudfAggregate {
  override lazy val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (col: cudf.ColumnVector) => col.reduce(ReductionAggregation.mergeLists(), DType.LIST)
  override lazy val groupByAggregate: GroupByAggregation =
    GroupByAggregation.mergeLists()
  override val name: String = "CudfMergeLists"
}

/**
 * Spark handles NaN's equality by different way for non-nested float/double and float/double
 * in nested types. When we use non-nested versions of floats and doubles, NaN values are
 * considered unequal, but when we collect sets of nested versions, NaNs are considered equal
 * on the CPU. Spark 4.2 changed non-nested NaNs to be equal too, so use a shim helper
 * for the non-nested NaN equality in CudfCollectSet and CudfMergeSets.
 * Note that dataType is ArrayType(child.dataType) here.
 */
class CudfCollectSet(
    override val dataType: DataType,
    nullPolicy: NullPolicy) extends CudfAggregate {
  private lazy val reductionCollectSet: ReductionAggregation = dataType match {
    case ArrayType(FloatType | DoubleType, _) =>
      ReductionAggregation.collectSet(
        nullPolicy, NullEquality.EQUAL, TypeUtilsShims.collectSetFloatNanEquality)
    case _: DataType =>
      ReductionAggregation.collectSet(
        nullPolicy, NullEquality.EQUAL, NaNEquality.ALL_EQUAL)
  }

  override lazy val groupByAggregate: GroupByAggregation = dataType match {
    case ArrayType(FloatType | DoubleType, _) =>
      GroupByAggregation.collectSet(
        nullPolicy, NullEquality.EQUAL, TypeUtilsShims.collectSetFloatNanEquality)
    case _: DataType =>
      GroupByAggregation.collectSet(
        nullPolicy, NullEquality.EQUAL, NaNEquality.ALL_EQUAL)
  }
  override val name: String = "CudfCollectSet"

  override lazy val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (col: cudf.ColumnVector) => {
      val rowCount = Math.toIntExact(col.getRowCount)
      if (nullPolicy == NullPolicy.INCLUDE && rowCount > 0) {
        // cuDF reduction collectSet currently drops nulls for some INCLUDE cases. Use the
        // group-by implementation for single-group reductions to preserve Spark's null semantics.
        withResource(Scalar.fromInt(0)) { keyScalar =>
          withResource(ColumnVector.fromScalar(keyScalar, rowCount)) { keys =>
            withResource(new cudf.Table(keys, col)) { table =>
              withResource(table.groupBy(0).aggregate(groupByAggregate.onColumn(1))) { result =>
                result.getColumn(1).getScalarElement(0)
              }
            }
          }
        }
      } else {
        col.reduce(reductionCollectSet, DType.LIST)
      }
    }
}

class CudfMergeSets(override val dataType: DataType) extends CudfAggregate {
  override lazy val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (col: cudf.ColumnVector) => {
      val mergeSets = dataType match {
        case ArrayType(FloatType | DoubleType, _) =>
          ReductionAggregation.mergeSets(
            NullEquality.EQUAL, TypeUtilsShims.collectSetFloatNanEquality)
        case _: DataType =>
          ReductionAggregation.mergeSets(NullEquality.EQUAL, NaNEquality.ALL_EQUAL)
      }
      col.reduce(mergeSets, DType.LIST)
    }
  override lazy val groupByAggregate: GroupByAggregation = dataType match {
    case ArrayType(FloatType | DoubleType, _) =>
      GroupByAggregation.mergeSets(NullEquality.EQUAL, TypeUtilsShims.collectSetFloatNanEquality)
    case _: DataType =>
      GroupByAggregation.mergeSets(NullEquality.EQUAL, NaNEquality.ALL_EQUAL)
  }
  override val name: String = "CudfMergeSets"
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
  def newFirstExcludeNulls(dataType: DataType): CudfAggregate =
    new CudfNthLikeAggregate("CudfFirst", dataType, 0, NullPolicy.EXCLUDE)

  def newFirstIncludeNulls(dataType: DataType): CudfAggregate =
    new CudfNthLikeAggregate("CudfFirst", dataType, 0, NullPolicy.INCLUDE)

  def newLastExcludeNulls(dataType: DataType): CudfAggregate =
    new CudfNthLikeAggregate("CudfLast", dataType, -1, NullPolicy.EXCLUDE)

  def newLastIncludeNulls(dataType: DataType): CudfAggregate =
    new CudfNthLikeAggregate("CudfLast", dataType, -1, NullPolicy.INCLUDE)
}

/**
 * This class is only used by the M2 class aggregates, do not confuse this with GpuAverage.
 * In the future, this aggregate class should be removed and the mean values should be
 * generated in the output of libcudf's M2 aggregate.
 */
class CudfMean extends CudfAggregate {
  override lazy val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (col: cudf.ColumnVector) => {
      val count = col.getRowCount - col.getNullCount
      if (count == 0) {
        Scalar.fromDouble(0.0)
      } else {
        withResource(col.sum(DType.FLOAT64)) { sum =>
          Scalar.fromDouble(sum.getDouble / count.toDouble)
        }
      }
    }

  override lazy val groupByAggregate: GroupByAggregation = GroupByAggregation.mean()

  override val name: String = "CudfMeanForM2"

  override def dataType: DataType = DoubleType
}

class CudfM2 extends CudfAggregate {
  override lazy val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (col: cudf.ColumnVector) => {
      val count = col.getRowCount - col.getNullCount
      if (count == 0) {
        Scalar.fromDouble(0.0)
      } else {
        withResource(col.sum(DType.FLOAT64)) { sum =>
          val mean = sum.getDouble / count.toDouble
          withResource(col.reduce(ReductionAggregation.sumOfSquares(), DType.FLOAT64)) { sumSqr =>
            Scalar.fromDouble(sumSqr.getDouble - mean * mean * count.toDouble)
          }
        }
      }
    }

  override lazy val groupByAggregate: GroupByAggregation = GroupByAggregation.M2()

  override val name: String = "CudfM2"
  override def dataType: DataType = DoubleType
}

class CudfMergeM2 extends CudfAggregate {
  override lazy val reductionAggregate: cudf.ColumnVector => cudf.Scalar =
    (col: cudf.ColumnVector) => {
      NvtxRegistry.REDUCTION_MERGE_M2 {
        val (mergeN, mergeMean, mergeM2) = withResource(col.copyToHost()) { hcv =>
          withResource(hcv.getChildColumnView(0)) { partialN =>
            withResource(hcv.getChildColumnView(1)) { partialMean =>
              withResource(hcv.getChildColumnView(2)) { partialM2 =>
                var mergeN: Double = 0
                var mergeMean: Double = 0.0
                var mergeM2: Double = 0.0

                for (i <- 0 until partialN.getRowCount.toInt) {
                  val n = partialN.getDouble(i)
                  if (n > 0) {
                    val mean = partialMean.getDouble(i)
                    val m2 = partialM2.getDouble(i)
                    if (mergeN == 0.0) {
                      mergeN = n
                      mergeMean = mean
                      mergeM2 = m2
                    } else {
                      val delta = mean - mergeMean
                      val newN = mergeN + n
                      val deltaN = delta / newN
                      mergeM2 += m2 + delta * deltaN * mergeN * n
                      mergeMean += deltaN * n
                      mergeN = newN
                    }
                  }
                }

                (mergeN, mergeMean, mergeM2)
              }
            }
          }
        }
        withResource(Seq(mergeN, mergeMean, mergeM2)
            .safeMap(value => ColumnVector.fromDoubles(value))) {
          case Seq(cvMergeN, cvMergeMean, cvMergeM2) =>
            Scalar.structFromColumnViews(cvMergeN, cvMergeMean, cvMergeM2)
        }
      }
    }

  override lazy val groupByAggregate: GroupByAggregation = GroupByAggregation.mergeM2()

  override val name: String = "CudfMergeM2"
  override val dataType: DataType =
    StructType(
      StructField("n", DoubleType, nullable = false) ::
        StructField("avg", DoubleType, nullable = true) ::
        StructField("m2", DoubleType, nullable = true) :: Nil)
}

object GpuMin{
  def apply(child: Expression): GpuMin = child.dataType match {
    case FloatType | DoubleType => GpuFloatMin(child)
    case _ => GpuBasicMin(child)
  }
}

abstract class GpuMin(child: Expression) extends GpuAggregateFunction
    with GpuBatchedRunningWindowWithFixer
    with GpuUnboundToUnboundWindowWithFixer
    with GpuAggregateWindowFunction
    with GpuRunningWindowFunction
    with Serializable {
  override lazy val initialValues: Seq[GpuLiteral] = Seq(GpuLiteral(null, child.dataType))
  override lazy val inputProjection: Seq[Expression] = Seq(child)
  override lazy val updateAggregates: Seq[CudfAggregate] = Seq(new CudfMin(child.dataType))
  override lazy val mergeAggregates: Seq[CudfAggregate] = Seq(new CudfMin(child.dataType))

  private lazy val cudfMin = AttributeReference("min", child.dataType)()
  override lazy val evaluateExpression: Expression = cudfMin
  override lazy val aggBufferAttributes: Seq[AttributeReference] = cudfMin :: Nil

  // Copied from Min
  override def nullable: Boolean = true
  override def dataType: DataType = child.dataType
  override def children: Seq[Expression] = child :: Nil
  override def checkInputDataTypes(): TypeCheckResult =
    TypeUtils.checkForOrderingExpr(child.dataType, "function gpu min")

  // GENERAL WINDOW FUNCTION
  override lazy val windowInputProjection: Seq[Expression] = inputProjection
  override def windowAggregation(
      inputs: Seq[(ColumnVector, Int)]): RollingAggregationOnColumn =
    RollingAggregation.min().onColumn(inputs.head._2)

  // RUNNING WINDOW
  override def newFixer(): BatchedRunningWindowFixer =
    new BatchedRunningWindowBinaryFixer(BinaryOp.NULL_MIN, "min")

  // UNBOUNDED TO UNBOUNDED WINDOW
  override def newUnboundedToUnboundedFixer: BatchedUnboundedToUnboundedWindowFixer =
    new BatchedUnboundedToUnboundedBinaryFixer(BinaryOp.NULL_MIN, dataType)

  override def groupByScanInputProjection(isRunningBatched: Boolean): Seq[Expression] =
    inputProjection

  override def groupByScanAggregation(
      isRunningBatched: Boolean): Seq[AggAndReplace[GroupByScanAggregation]] =
    Seq(AggAndReplace(GroupByScanAggregation.min(), Some(ReplacePolicy.PRECEDING)))

  override def isGroupByScanSupported: Boolean = child.dataType match {
    case StringType | TimestampType | DateType => false
    case _ => true
  }

  override def scanInputProjection(isRunningBatched: Boolean): Seq[Expression] = inputProjection
  override def scanAggregation(isRunningBatched: Boolean): Seq[AggAndReplace[ScanAggregation]] =
    Seq(AggAndReplace(ScanAggregation.min(), Some(ReplacePolicy.PRECEDING)))

  override def isScanSupported: Boolean  = child.dataType match {
    case TimestampType | DateType => false
    case _ => true
  }
}

/** Min aggregation without `Nan` handling */
case class GpuBasicMin(child: Expression) extends GpuMin(child)

/** GpuMin for FloatType and DoubleType to handle `Nan`s.
 *
 * In Spark, `Nan` is the max float value, however in cuDF, the calculation
 * involving `Nan` is undefined.
 * We design a workaround method here to match the Spark's behaviour.
 * The high level idea is:
 *   if the column contains only `Nan`s or `null`s
 *   then
       if the column contains `Nan`
 *     then return `Nan`
 *     else return null
 *   else
 *     replace all `Nan`s with nulls;
 *     use cuDF kernel to find the min value
 */
case class GpuFloatMin(child: Expression) extends GpuMin(child)
  with GpuReplaceWindowFunction {

  override val dataType: DataType = child.dataType match {
    case FloatType | DoubleType => child.dataType
    case t => throw new IllegalStateException(s"child type $t is not FloatType or DoubleType")
  }

  protected val nan: Any = child.dataType match {
    case FloatType => Float.NaN
    case DoubleType => Double.NaN
    case t => throw new IllegalStateException(s"child type $t is not FloatType or DoubleType")
  }

  protected lazy val updateAllNansOrNulls = CudfAll()
  protected lazy val updateHasNan = CudfAny()
  protected lazy val updateMinVal = new CudfMin(dataType)

  protected lazy val mergeAllNansOrNulls = CudfAll()
  protected lazy val mergeHasNan = CudfAny()
  protected lazy val mergeMinVal = new CudfMin(dataType)

  // Project 3 columns:
  // 1. A boolean column indicating whether the values in `child` are `Nan`s or `null`s
  // 2. A boolean column indicating whether the values in `child` are `Nan`s
  // 3. Replace all `Nan`s in the `child` with `null`s
  override lazy val inputProjection: Seq[Expression] = Seq(
    GpuOr(GpuIsNan(child), GpuIsNull(child)),
    GpuIsNan(child),
    // We must eliminate all Nans before calling the cuDF min kernel.
    // As this expression is only used when `allNansOrNulls` = false,
    // and `Nan` is the max value in Spark, the elimination will
    // not affect the final result.
    GpuNansToNulls(child)
  )
  // 1. Check if all values in the `child` are `Nan`s or `null`s
  // 2. Check if `child` contains `Nan`
  // 3. Calculate the min value on `child` with all `Nan`s has been replaced.
  override lazy val updateAggregates: Seq[CudfAggregate] =
    Seq(updateAllNansOrNulls, updateHasNan, updateMinVal)

  // If the column only contains `Nan`s or `null`s
  // Then
  //   if the column contains `Nan`
  //   then return `Nan`
  //   else return `null`
  // Else return the min value
  override lazy val postUpdate: Seq[Expression] = Seq(
    GpuIf(
      updateAllNansOrNulls.attr,
      GpuIf(
        updateHasNan.attr, GpuLiteral(nan, dataType), GpuLiteral(null, dataType)
      ),
      updateMinVal.attr
    )
  )

  // Same logic as the `inputProjection` stage.
  override lazy val preMerge: Seq[Expression] = Seq (
    GpuOr(GpuIsNan(evaluateExpression), GpuIsNull(evaluateExpression)),
    GpuIsNan(evaluateExpression),
    GpuNansToNulls(evaluateExpression)
  )

  // Same logic as the `updateAggregates` stage.
  override lazy val mergeAggregates: Seq[CudfAggregate] =
    Seq(mergeAllNansOrNulls, mergeHasNan, mergeMinVal)

  // Same logic as the `postUpdate` stage.
  override lazy val postMerge: Seq[Expression] = Seq(
    GpuIf(
      mergeAllNansOrNulls.attr,
      GpuIf(
        mergeHasNan.attr, GpuLiteral(nan, dataType), GpuLiteral(null, dataType)
      ),
      mergeMinVal.attr
    )
  )

  // We should always override the windowing expression to handle `Nan`.
  override def shouldReplaceWindow(spec: GpuWindowSpecDefinition): Boolean = true

  override def windowReplacement(spec: GpuWindowSpecDefinition): Expression = {
    // The `GpuBasicMin` here has the same functionality as `CudfAll`,
    // as `true > false` in cuDF.
    val allNansOrNull = GpuWindowExpression(
      GpuBasicMin(GpuOr(GpuIsNan(child), GpuIsNull(child))), spec
    )
    val hasNan = GpuWindowExpression(GpuBasicMax(GpuIsNan(child)), spec)
    // We use `GpuBasicMin` but not `GpuMin` to avoid self recursion.
    val min = GpuWindowExpression(GpuBasicMin(GpuNansToNulls(child)), spec)
    GpuIf(
      allNansOrNull,
      GpuIf(hasNan, GpuLiteral(nan, dataType), GpuLiteral(null, dataType)),
      min
    )
  }
}

object GpuMax {
  def apply(child: Expression): GpuMax = {
    child.dataType match {
      case FloatType | DoubleType => GpuFloatMax(child)
      case _ => GpuBasicMax(child)
    }
  }
}

abstract class GpuMax(child: Expression) extends GpuAggregateFunction
    with GpuBatchedRunningWindowWithFixer
    with GpuUnboundToUnboundWindowWithFixer
    with GpuAggregateWindowFunction
    with GpuRunningWindowFunction
    with Serializable {
  override lazy val initialValues: Seq[GpuLiteral] = Seq(GpuLiteral(null, child.dataType))
  override lazy val inputProjection: Seq[Expression] = Seq(child)
  override lazy val updateAggregates: Seq[CudfAggregate] = Seq(new CudfMax(dataType))
  override lazy val mergeAggregates: Seq[CudfAggregate] = Seq(new CudfMax(dataType))

  private lazy val cudfMax = AttributeReference("max", child.dataType)()
  override lazy val evaluateExpression: Expression = cudfMax
  override lazy val aggBufferAttributes: Seq[AttributeReference] = cudfMax :: Nil

  // Copied from Max
  override def nullable: Boolean = true
  override def dataType: DataType = child.dataType
  override def children: Seq[Expression] = child :: Nil
  override def checkInputDataTypes(): TypeCheckResult =
    TypeUtils.checkForOrderingExpr(child.dataType, "function gpu max")

  // GENERAL WINDOW FUNCTION
  override lazy val windowInputProjection: Seq[Expression] = inputProjection
  override def windowAggregation(
      inputs: Seq[(ColumnVector, Int)]): RollingAggregationOnColumn =
    RollingAggregation.max().onColumn(inputs.head._2)

  // RUNNING WINDOW
  override def newFixer(): BatchedRunningWindowFixer =
    new BatchedRunningWindowBinaryFixer(BinaryOp.NULL_MAX, "max")

  // UNBOUNDED TO UNBOUNDED WINDOW
  override def newUnboundedToUnboundedFixer: BatchedUnboundedToUnboundedWindowFixer =
    new BatchedUnboundedToUnboundedBinaryFixer(BinaryOp.NULL_MAX, dataType)

  override def groupByScanInputProjection(isRunningBatched: Boolean): Seq[Expression] =
    inputProjection

  override def groupByScanAggregation(
      isRunningBatched: Boolean): Seq[AggAndReplace[GroupByScanAggregation]] =
    Seq(AggAndReplace(GroupByScanAggregation.max(), Some(ReplacePolicy.PRECEDING)))

  override def isGroupByScanSupported: Boolean = child.dataType match {
    case StringType | TimestampType | DateType => false
    case _ => true
  }

  override def scanInputProjection(isRunningBatched: Boolean): Seq[Expression] = inputProjection
  override def scanAggregation(isRunningBatched: Boolean): Seq[AggAndReplace[ScanAggregation]] =
    Seq(AggAndReplace(ScanAggregation.max(), Some(ReplacePolicy.PRECEDING)))

  override def isScanSupported: Boolean = child.dataType match {
    case TimestampType | DateType => false
    case _ => true
  }
}

/** Max aggregation without `Nan` handling */
case class GpuBasicMax(child: Expression) extends GpuMax(child)

/** Max aggregation for FloatType and DoubleType to handle `Nan`s.
 *
 * In Spark, `Nan` is the max float value, however in cuDF, the calculation
 * involving `Nan` is undefined.
 * We design a workaround method here to match the Spark's behaviour.
 * The high level idea is that, in the projection stage, we create another
 * column `isNan`. If any value in this column is true, return `Nan`,
 * Else, return what `GpuBasicMax` returns.
 */
case class GpuFloatMax(child: Expression) extends GpuMax(child)
    with GpuReplaceWindowFunction{

  override val dataType: DataType = child.dataType match {
    case FloatType | DoubleType => child.dataType
    case t => throw new IllegalStateException(s"child type $t is not FloatType or DoubleType")
  }
  protected val nan: Any = child.dataType match {
      case FloatType => Float.NaN
      case DoubleType => Double.NaN
      case t => throw new IllegalStateException(s"child type $t is not FloatType or DoubleType")
  }

  protected lazy val updateIsNan = CudfAny()
  protected lazy val updateMaxVal = new CudfMax(dataType)
  protected lazy val mergeIsNan = CudfAny()
  protected lazy val mergeMaxVal = new CudfMax(dataType)

  // Project 2 columns. The first one is the target column, second one is a
  // Boolean column indicating whether the values in the target column are` Nan`s.
  override lazy val inputProjection: Seq[Expression] = Seq(child, GpuIsNan(child))
  // Execute the `CudfMax` on the target column. At the same time,
  // execute the `CudfAny` on the `isNan` column.
  override lazy val updateAggregates: Seq[CudfAggregate] = Seq(updateMaxVal, updateIsNan)
  // If there is `Nan` value in the target column, return `Nan`
  // else return what the `CudfMax` returns
  override lazy val postUpdate: Seq[Expression] =
    Seq(
      GpuIf(updateIsNan.attr, GpuLiteral(nan, dataType), updateMaxVal.attr)
    )

  // Same logic as the `inputProjection` stage.
  override lazy val preMerge: Seq[Expression] =
    Seq(evaluateExpression, GpuIsNan(evaluateExpression))
  // Same logic as the `updateAggregates` stage.
  override lazy val mergeAggregates: Seq[CudfAggregate] = Seq(mergeMaxVal,  mergeIsNan)
  // Same logic as the `postUpdate` stage.
  override lazy val postMerge: Seq[Expression] =
    Seq(
      GpuIf(mergeIsNan.attr, GpuLiteral(nan, dataType), mergeMaxVal.attr)
    )

  // We should always override the windowing expression to handle `Nan`.
  override def shouldReplaceWindow(spec: GpuWindowSpecDefinition): Boolean =  true

  override def windowReplacement(spec: GpuWindowSpecDefinition): Expression = {
    // The `GpuBasicMax` here has the same functionality as `CudfAny`,
    // as `true > false` in cuDF.
    val isNan = GpuWindowExpression(GpuBasicMax(GpuIsNan(child)), spec)
    // We use `GpuBasicMax` but not `GpuMax` to avoid self recursion.
    val max = GpuWindowExpression(GpuBasicMax(child), spec)
    GpuIf(isNan, GpuLiteral(nan, dataType), max)
  }
}

/**
 * Extracts the sum value from a `CudfSumOverflow` struct column `{sum: T, overflow: BOOL8}` and
 * applies overflow handling (throwing in ANSI mode or setting NULL in non-ANSI mode).
 *
 * Handles both libcudf GroupBy and Reduction null representations:
 * - GroupBy all-null groups produce a NULL parent struct while leaving child columns non-null
 *   (`sum = 0`, `overflow = false`).
 * - Reduction empty/all-null inputs produce a valid parent struct with a NULL `sum` child and
 *   `false` `overflow` child.
 *
 * @param sumOverflowExpr    expression producing the `CudfSumOverflow` struct column
 * @param dataType           output data type (`LongType` or DECIMAL128 `DecimalType`)
 * @param nullOnOverflow     whether to produce NULL on overflow (false = ANSI mode throws)
 * @param extOverflow        optional external overflow boolean expression from a prior stage
 * @param zeroOnEmpty        whether to replace non-overflow empty (all-null) groups with zero so
 *                           downstream merge `GpuIsNull(sum)` only flags true overflows
 * @param checkDecimalBounds whether to also validate decimal precision bounds (`10^p - 1`) in
 *                           the same post-processing pass, avoiding a separate full-column copy
 */
case class GpuExtractSumOverflow(
    sumOverflowExpr: Expression,
    dataType: DataType,
    nullOnOverflow: Boolean,
    extOverflow: Option[Expression],
    zeroOnEmpty: Boolean,
    checkDecimalBounds: Boolean = false) extends GpuExpression with ShimExpression {

  private val isForDecimal: Boolean = dataType match {
    case dt: DecimalType if dt.precision > DType.DECIMAL64_MAX_PRECISION => true
    case LongType => false
    case other => throw new IllegalArgumentException(s"$other is not supported here")
  }

  require(!checkDecimalBounds || isForDecimal,
    s"checkDecimalBounds is only supported for DECIMAL128 types, got $dataType")

  @transient
  private lazy val cudfType: DType = dataType match {
    case dt: DecimalType if dt.precision > DType.DECIMAL64_MAX_PRECISION =>
      DecimalUtil.createCudfDecimal(dt)
    case LongType => DType.INT64
    case other => throw new IllegalArgumentException(s"$other is not supported here")
  }

  // SPARK-39190: snapshot Origin at construction so ANSI exceptions retain SQL query context.
  val capturedOrigin: Origin = origin

  override def withNewChildrenInternal(newChildren: IndexedSeq[Expression]): Expression =
    CurrentOrigin.withOrigin(capturedOrigin) {
      copy(
        sumOverflowExpr = newChildren.head,
        extOverflow = extOverflow.map(_ => newChildren(1)))
    }

  override def hasSideEffects: Boolean = !nullOnOverflow || super.hasSideEffects

  override def nullable: Boolean = true

  private def replaceParentOrChildNulls(
      childView: ColumnView,
      structIsNullOpt: Option[ColumnVector],
      makeFallback: () => Scalar): Option[ColumnVector] = {
    val childHasNulls = childView.getNullCount > 0
    if (structIsNullOpt.isEmpty && !childHasNulls) {
      None
    } else {
      withResource(makeFallback()) { fallbackScalar =>
        (structIsNullOpt, childHasNulls) match {
          case (Some(structIsNull), true) =>
            withResource(childView.isNull()) { childIsNull =>
              withResource(structIsNull.or(childIsNull)) { anyNull =>
                Some(anyNull.ifElse(fallbackScalar, childView))
              }
            }
          case (Some(structIsNull), false) =>
            Some(structIsNull.ifElse(fallbackScalar, childView))
          case (None, true) =>
            Some(childView.replaceNulls(fallbackScalar))
          case (None, false) =>
            None
        }
      }
    }
  }

  private def buildNormalizedSum(
      sumView: ColumnView,
      structIsNullOpt: Option[ColumnVector]): Option[ColumnVector] = {
    if (zeroOnEmpty) {
      // Empty groups (parent struct NULL from GroupBy or sum child NULL from Reduction) must
      // become 0 so preMerge's GpuIsNull(sum) only signals real overflow, never an empty group.
      replaceParentOrChildNulls(
        sumView, structIsNullOpt, () => GpuDivModLike.makeZeroScalar(cudfType))
    } else {
      // Empty groups must be NULL. GroupBy leaves sum_child non-null (0) while marking
      // the parent struct NULL, so superimpose parent nulls onto sumView here.
      structIsNullOpt.map { structIsNull =>
        withResource(Scalar.fromNull(cudfType)) { nullScalar =>
          structIsNull.ifElse(nullScalar, sumView)
        }
      }
    }
  }

  private def combineExtOverflow(
      extExpr: Expression,
      batch: ColumnarBatch,
      localOverflowView: ColumnView): ColumnVector = {
    withResource(extExpr.columnarEval(batch)) { extOverflowCol =>
      val extBase = extOverflowCol.getBase
      if (extBase.getNullCount > 0) {
        val cleanExt = withResource(Scalar.fromBool(false)) { falseScalar =>
          extBase.replaceNulls(falseScalar)
        }
        withResource(cleanExt) { _ =>
          cleanExt.or(localOverflowView)
        }
      } else {
        extBase.or(localOverflowView)
      }
    }
  }

  private def buildHasOverflow(
      overflowView: ColumnView,
      structIsNullOpt: Option[ColumnVector],
      batch: ColumnarBatch): Option[ColumnVector] = {
    val cleanLocalOpt = replaceParentOrChildNulls(
      overflowView, structIsNullOpt, () => Scalar.fromBool(false))
    extOverflow match {
      case Some(extExpr) =>
        withResource(cleanLocalOpt) { _ =>
          Some(combineExtOverflow(extExpr, batch, cleanLocalOpt.getOrElse(overflowView)))
        }
      case None =>
        cleanLocalOpt
    }
  }

  private def throwAnsiWrapOverflow(): Nothing = {
    val msg = if (isForDecimal) "Overflow in sum of decimals." else "overflow in sum"
    throw RapidsErrorUtils.arithmeticOverflowError(msg, capturedOrigin)
  }

  private def checkAnsiOverflowAndBounds(
      sumToCheck: ColumnView,
      hasOverflowView: ColumnView): Unit = {
    if (checkDecimalBounds) {
      val decType = dataType.asInstanceOf[DecimalType]
      withResource(DecimalUtil.outOfBounds(sumToCheck, decType)) { outOfBounds =>
        // Fuse 128-bit wrap overflow and decimal precision bounds into one host-syncing any()
        // on the common no-overflow path. NULL_LOGICAL_OR keeps (true OR NULL) == true even when
        // sumToCheck contains NULL empty groups.
        val anyProblem = withResource(
            hasOverflowView.binaryOp(BinaryOp.NULL_LOGICAL_OR, outOfBounds, DType.BOOL8)) {
          combined =>
            withResource(combined.any()) { anyScalar =>
              anyScalar.isValid && anyScalar.getBoolean
            }
        }
        if (anyProblem) {
          // Cold error path: preserve wrap-overflow precedence over decimal-precision error.
          withResource(hasOverflowView.any()) { wrapAny =>
            if (wrapAny.isValid && wrapAny.getBoolean) {
              throwAnsiWrapOverflow()
            }
          }
          throw RoundingErrorUtil.cannotChangeDecimalPrecisionError(
            sumToCheck, outOfBounds, decType)
        }
      }
    } else {
      withResource(hasOverflowView.any()) { anyProblem =>
        if (anyProblem.isValid && anyProblem.getBoolean) {
          throwAnsiWrapOverflow()
        }
      }
    }
  }

  private def applyAnsiOverflow(
      sumView: ColumnView,
      structIsNullOpt: Option[ColumnVector],
      hasOverflowView: ColumnView): GpuColumnVector = {
    buildNormalizedSum(sumView, structIsNullOpt) match {
      case Some(col) =>
        closeOnExcept(col) { _ =>
          checkAnsiOverflowAndBounds(col, hasOverflowView)
          GpuColumnVector.from(col, dataType)
        }
      case None =>
        checkAnsiOverflowAndBounds(sumView, hasOverflowView)
        GpuColumnVector.from(sumView.copyToColumnVector(), dataType)
    }
  }

  private def maskNonAnsiOverflow(
      sumToMask: ColumnView,
      hasOverflowView: ColumnView): GpuColumnVector = {
    val combinedMaskOpt = if (checkDecimalBounds) {
      val decType = dataType.asInstanceOf[DecimalType]
      Some(withResource(DecimalUtil.outOfBounds(sumToMask, decType)) { outOfBounds =>
        hasOverflowView.or(outOfBounds)
      })
    } else {
      None
    }
    withResource(combinedMaskOpt) { _ =>
      val finalMask: ColumnView = combinedMaskOpt.getOrElse(hasOverflowView)
      withResource(Scalar.fromNull(cudfType)) { nullScalar =>
        GpuColumnVector.from(finalMask.ifElse(nullScalar, sumToMask), dataType)
      }
    }
  }

  private def applyNonAnsiZeroFalse(
      sumView: ColumnView,
      structIsNullOpt: Option[ColumnVector],
      hasOverflowView: ColumnView): GpuColumnVector = {
    // Both empty groups (structIsNull) and overflowed groups map to NULL, so fuse the 1-byte
    // boolean masks before a single full-width ifElse pass.
    val nullOrOverflowOpt = structIsNullOpt.map(_.or(hasOverflowView))
    withResource(nullOrOverflowOpt) { _ =>
      maskNonAnsiOverflow(sumView, nullOrOverflowOpt.getOrElse(hasOverflowView))
    }
  }

  private def evaluateWithStruct(
      structBase: ColumnVector,
      sumView: ColumnView,
      structIsNullOpt: Option[ColumnVector],
      batch: ColumnarBatch): Either[GpuColumnVector, (ColumnVector, ColumnVector)] = {
    withResource(structBase.getChildColumnView(CudfSumOverflow.OVERFLOW_CHILD_INDEX)) {
      overflowView =>
        if (nullOnOverflow && zeroOnEmpty) {
          replaceParentOrChildNulls(
            sumView, structIsNullOpt, () => GpuDivModLike.makeZeroScalar(cudfType)) match {
            case Some(normalizedSum) =>
              closeOnExcept(normalizedSum) { _ =>
                val ownedOverflow = buildHasOverflow(overflowView, structIsNullOpt, batch)
                  .getOrElse(overflowView.copyToColumnVector())
                Right((normalizedSum, ownedOverflow))
              }
            case None =>
              withResource(buildHasOverflow(overflowView, structIsNullOpt, batch)) {
                hasOverflowOpt =>
                  Left(maskNonAnsiOverflow(sumView, hasOverflowOpt.getOrElse(overflowView)))
              }
          }
        } else {
          withResource(buildHasOverflow(overflowView, structIsNullOpt, batch)) { hasOverflowOpt =>
            val hasOverflowView: ColumnView = hasOverflowOpt.getOrElse(overflowView)
            if (!nullOnOverflow) {
              Left(applyAnsiOverflow(sumView, structIsNullOpt, hasOverflowView))
            } else {
              Left(applyNonAnsiZeroFalse(sumView, structIsNullOpt, hasOverflowView))
            }
          }
        }
    }
  }

  private def extractMaterialized(
      batch: ColumnarBatch): Either[GpuColumnVector, (ColumnVector, ColumnVector)] = {
    withResource(sumOverflowExpr.columnarEval(batch)) { structCol =>
      val structBase = structCol.getBase
      CudfSumOverflow.assertStructLayout(structBase)
      withResource(structBase.getChildColumnView(CudfSumOverflow.SUM_CHILD_INDEX)) { sumView =>
        assert(sumView.getType.getTypeId == cudfType.getTypeId,
          s"Expected ${cudfType.getTypeId}, got ${sumView.getType}")
        val structIsNullOpt = if (structBase.getNullCount > 0) {
          Some(structBase.isNull())
        } else {
          None
        }
        withResource(structIsNullOpt) { _ =>
          evaluateWithStruct(structBase, sumView, structIsNullOpt, batch)
        }
      }
    }
  }

  override def columnarEval(batch: ColumnarBatch): GpuColumnVector =
    CurrentOrigin.withOrigin(capturedOrigin) {
      extractMaterialized(batch) match {
        case Left(result) => result
        case Right((normalizedSum, hasOverflow)) =>
          // structCol, child views, and structIsNullOpt are already closed here, keeping peak
          // VRAM at 2x column width during the final non-ANSI ifElse.
          withResource(normalizedSum) { _ =>
            withResource(hasOverflow) { _ =>
              maskNonAnsiOverflow(normalizedSum, hasOverflow)
            }
          }
      }
    }

  override def children: Seq[Expression] = sumOverflowExpr +: extOverflow.toSeq
}

/**
 * Computes the `isEmpty` boolean buffer column from a `CudfSumOverflow` struct column.
 * In libcudf GroupBy, all-null groups set the parent struct null mask while leaving child 0
 * non-null; in Reduction, the parent struct is valid and child 0 (`sum`) is NULL. Therefore
 * a group is empty iff either the parent struct OR child 0 is NULL.
 */
case class GpuIsSumOverflowEmpty(child: Expression) extends GpuUnaryExpression {

  override def dataType: DataType = BooleanType

  override def nullable: Boolean = false

  override protected def doColumnar(input: GpuColumnVector): ColumnVector = {
    val structBase = input.getBase
    CudfSumOverflow.assertStructLayout(structBase)
    withResource(structBase.getChildColumnView(CudfSumOverflow.SUM_CHILD_INDEX)) { sumView =>
      val structHasNulls = structBase.getNullCount > 0
      val sumHasNulls = sumView.getNullCount > 0
      (structHasNulls, sumHasNulls) match {
        case (false, false) =>
          withResource(Scalar.fromBool(false)) { falseScalar =>
            ColumnVector.fromScalar(falseScalar, structBase.getRowCount.toInt)
          }
        case (true, false) =>
          structBase.isNull()
        case (false, true) =>
          sumView.isNull()
        case (true, true) =>
          withResource(structBase.isNull()) { sNull =>
            withResource(sumView.isNull()) { cNull =>
              sNull.or(cNull)
            }
          }
      }
    }
  }
}


/**
 * All decimal processing in Spark has overflow detection as a part of it. Either it replaces
 * the value with a null in non-ANSI mode, or it throws an exception in ANSI mode. Spark will also
 * do the processing for larger values as `Decimal` values which are based on `BigDecimal` and have
 * unbounded precision. So in most cases it is impossible to overflow/underflow so much that an
 * incorrect value is returned. Spark will just use more and more memory to hold the value and
 * then check for overflow at some point when the result needs to be turned back into a 128-bit
 * value.
 *
 * We cannot do the same thing. Instead we take three strategies to detect overflow.
 *
 * 1. For decimal values with a precision of 8 or under we follow Spark and do the SUM
 *    on the unscaled value as a long, and then bit-cast the result back to a Decimal value.
 *    this means that we can SUM `174,467,442,481` maximum or minimum decimal values with a
 *    precision of 8 before overflow can no longer be detected. It is much higher for decimal
 *    values with a smaller precision.
 * 2. For decimal values with a precision from 9 to 20 inclusive we sum them as 128-bit values.
 *    this is very similar to what we do in the first strategy. The main differences are that we
 *    use a 128-bit value when doing the sum, and we check for overflow after processing each batch.
 *    In the case of group-by and reduction that happens after the update stage and also after each
 *    merge stage. This gives us enough room that we can always detect overflow when summing a
 *    single batch. Even on a merge where we could be doing the aggregation on a batch that has
 *    all max output values in it.
 * 3. For values from 21 to 28 inclusive we have enough room to not check for overflow on teh update
 *    aggregation, but for the merge aggregation we need to do some extra checks. This is done by
 *    taking the digits above 28 and sum them separately. We then check to see if they would have
 *    overflowed the original limits. This lets us detect overflow in cases where the original
 *    value would have wrapped around. The reason this works is because we have a hard limit on the
 *    maximum number of values in a single batch being processed. `Int.MaxValue`, or about 2.2
 *    billion values. So we use a precision on the higher values that is large enough to handle
 *    2.2 billion values and still detect overflow. This equates to a precision of about 10 more
 *    than is needed to hold the higher digits. This effectively gives us unlimited overflow
 *    detection.
 * 4. For anything larger than precision 28 we do the same overflow detection for strategy 3, but
 *    also do it on the update aggregation. This lets us fully detect overflows in any stage of
 *    an aggregation.
 *
 * Note that for Window operations either there is no merge stage or it only has a single value
 * being merged into a batch instead of an entire batch being merged together. This lets us handle
 * the overflow detection with what is built into GpuAdd.
 */
object GpuDecimalSumOverflow {
  /**
   * The increase in precision for the output of a SUM from the input. This is hard coded by
   * Spark so we just have it here. This means that for most types without being limited to
   * a precision of 38 you get 10-billion+ values before an overflow would even be possible.
   */
  val sumPrecisionIncrease: Int = 10

  /**
   * Generally we want a guarantee that is at least 10x larger than the original overflow.
   */
  val extraGuaranteePrecision: Int = 1

  /**
   * The precision above which we need extra overflow checks while doing an update. This is because
   * anything above this precision could in theory overflow beyond detection within a single input
   * batch.
   */
  val updateCutoffPrecision: Int = 28

  /**
   * Whether a single-batch update SUM into `resultType` can exceed `10^resultType.precision - 1`
   * without wrapping 128-bit signed arithmetic. When `childType` is a `DecimalType` with the same
   * scale and at least `sumPrecisionIncrease` (10) fewer digits than `resultType`, summing at most
   * `Int.MaxValue` (~2.15e9) valid values in one cuDF batch is mathematically bounded by
   * `2.15e9 * (10^p - 1) < 10^(p + 10) - 1 <= 10^resultType.precision - 1`.
   */
  def needsUpdateDecimalBoundsCheck(childType: DataType, resultType: DecimalType): Boolean =
    childType match {
      case cd: DecimalType =>
        cd.scale != resultType.scale ||
          resultType.precision - cd.precision < sumPrecisionIncrease
      case _ => true
    }
}

/**
 * This is equivalent to what Spark does after a sum to check for overflow
 * `
 * If(isEmpty, Literal.create(null, resultType),
 *    CheckOverflowInSum(sum, d, !SQLConf.get.ansiEnabled))`
 *
 * But we are renaming it to avoid confusion with the overflow detection we do as a part of sum
 * itself that takes the place of the overflow checking that happens with add.
 */
case class GpuCheckOverflowAfterSum(
    data: Expression,
    isEmpty: Expression,
    dataType: DecimalType,
    nullOnOverflow: Boolean) extends GpuExpression with ShimExpression {

  override def nullable: Boolean = true

  override def toString: String =
    s"CheckOverflowAfterSum($data, $isEmpty, $dataType, $nullOnOverflow)"

  override def sql: String = data.sql

  // SPARK-39190: snapshot the Origin at construction so the SQL query context survives the
  // reflection-based plan reconstruction that resets `origin`.  GpuDecimalSum.evaluateExpression
  // (and friends) construct this node inside `CurrentOrigin.withOrigin(capturedOrigin)`, so the
  // origin field has the parser-set SQL string at construction time.
  val capturedOrigin: Origin = origin

  // Defensive: re-enter the captured origin around the case-class copy.  Spark's `withNewChildren`
  // and `makeCopy` already wrap with `CurrentOrigin.withOrigin(this.origin)`, but if any future
  // reconstruction path (e.g. direct reflection) bypasses that wrap, this override keeps the
  // parser-set SQL context attached to the rebound instance.
  override def withNewChildrenInternal(newChildren: IndexedSeq[Expression]): Expression =
    CurrentOrigin.withOrigin(capturedOrigin) {
      copy(data = newChildren(0), isEmpty = newChildren(1))
    }

  override def columnarEval(batch: ColumnarBatch): GpuColumnVector =
    CurrentOrigin.withOrigin(capturedOrigin) {
      val fixedData = withResource(data.columnarEval(batch)) { dataCol =>
        GpuCast.checkNFixDecimalBounds(dataCol.getBase, dataType, !nullOnOverflow)
      }
      withResource(fixedData) { _ =>
        withResource(isEmpty.columnarEval(batch)) { isEmptyCol =>
          val isEmptyBase = isEmptyCol.getBase
          if (!nullOnOverflow) {
            // ANSI mode
            val problem = withResource(fixedData.isNull) { isNull =>
              withResource(isEmptyBase.not()) { notEmpty =>
                isNull.and(notEmpty)
              }
            }
            withResource(problem) { _ =>
              withResource(problem.any()) { anyProblem =>
                if (anyProblem.isValid && anyProblem.getBoolean) {
                  throw new ArithmeticException("Overflow in sum of decimals.")
                }
              }
            }
            // No problems fall through...
          }
          withResource(GpuScalar.from(null, dataType)) { nullScale =>
            GpuColumnVector.from(isEmptyBase.ifElse(nullScale, fixedData), dataType)
          }
        }
      }
    }

  override def children: Seq[Expression] = Seq(data, isEmpty)
}

/**
 * This extracts the highest digits from a Decimal value as a part of doing a SUM.
 */
case class GpuDecimalSumHighDigits(
    input: Expression,
    originalInputType: DecimalType) extends GpuExpression with ShimExpression {

  override def nullable: Boolean = input.nullable

  override def toString: String = s"GpuDecimalSumHighDigits($input)"

  override def sql: String = input.sql

  override val dataType: DecimalType = DecimalType(originalInputType.precision +
      GpuDecimalSumOverflow.sumPrecisionIncrease + GpuDecimalSumOverflow.extraGuaranteePrecision -
      GpuDecimalSumOverflow.updateCutoffPrecision, 0)
  // Marking these as lazy because they are not serializable
  private lazy val outputDType = GpuColumnVector.getNonNestedRapidsType(dataType)
  private lazy val intermediateDType =
    DType.create(DType.DTypeEnum.DECIMAL128, outputDType.getScale)

  private lazy val divisionFactor: Decimal =
    Decimal(math.pow(10, GpuDecimalSumOverflow.updateCutoffPrecision))
  private val divisionType = DecimalType(38, 0)

  override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
    withResource(input.columnarEval(batch)) { inputCol =>
      val inputBase = inputCol.getBase
      // We don't have direct access to 128 bit ints so we use a decimal with a scale of 0
      // as a stand in.
      val bitCastInputType = DType.create(DType.DTypeEnum.DECIMAL128, 0)
      val divided = withResource(inputBase.bitCastTo(bitCastInputType)) { bitCastInput =>
        withResource(GpuScalar.from(divisionFactor, divisionType)) { divisor =>
          bitCastInput.div(divisor, intermediateDType)
        }
      }
      val ret = withResource(divided) { divided =>
        if (divided.getType.equals(outputDType)) {
          divided.incRefCount()
        } else {
          divided.castTo(outputDType)
        }
      }
      GpuColumnVector.from(ret, dataType)
    }
  }

  override def children: Seq[Expression] = Seq(input)
}

object GpuSum {
  def apply(
      child: Expression,
      resultType: DataType,
      failOnErrorOverride: Boolean = SQLConf.get.ansiEnabled,
      forceWindowSumToNotBeReplaced: Boolean = false): GpuSum = {
    resultType match {
      case dt: DecimalType =>
        if (dt.precision > Decimal.MAX_LONG_DIGITS) {
          GpuDecimal128Sum(child, dt, failOnErrorOverride, forceWindowSumToNotBeReplaced)
        } else {
          GpuBasicDecimalSum(child, dt, failOnErrorOverride)
        }
      case _ => GpuBasicSum(child, resultType, failOnErrorOverride)
    }
  }
}

abstract class GpuSum(
    child: Expression,
    resultType: DataType,
    failOnErrorOverride: Boolean)
    extends GpuAggregateFunction
        with ImplicitCastInputTypes
        with GpuBatchedRunningWindowWithFixer
        with GpuAggregateWindowFunction
        with GpuRunningWindowFunction
        with Serializable {

  override lazy val initialValues: Seq[GpuLiteral] = Seq(GpuLiteral(null, resultType))

  def inputProjectionImpl: Seq[Expression] = if (child.dataType != resultType) {
    Seq(GpuCast(child, resultType, ansiMode = failOnErrorOverride)())
  } else {
    Seq(child)
  }

  override lazy val inputProjection: Seq[Expression] = inputProjectionImpl

  protected lazy val updateSum: CudfAggregate = new CudfSum(resultType)

  def updateAggregatesImpl: Seq[CudfAggregate] = Seq(updateSum)
  override lazy val updateAggregates: Seq[CudfAggregate] = updateAggregatesImpl

  def postUpdateImpl: Seq[Expression] =
    Seq(GpuCast(updateAggregates.head.attr, resultType, ansiMode = failOnErrorOverride)())
  override lazy val postUpdate: Seq[Expression] = postUpdateImpl

  // output of GpuSum
  protected lazy val sum: AttributeReference = AttributeReference("sum", resultType)()

  override lazy val aggBufferAttributes: Seq[AttributeReference] = sum :: Nil

  protected lazy val mergeSum: CudfAggregate = new CudfSum(resultType)

  def mergeAggregatesImpl: Seq[CudfAggregate] = Seq(mergeSum)
  override lazy val mergeAggregates: Seq[CudfAggregate] = mergeAggregatesImpl

  override lazy val evaluateExpression: Expression = sum

  // Copied from Sum
  override def nullable: Boolean = true
  override def dataType: DataType = resultType
  override def children: Seq[Expression] = child :: Nil
  override def inputTypes: Seq[AbstractDataType] = Seq(NumericType)
  override def checkInputDataTypes(): TypeCheckResult =
    TypeUtilsShims.checkForNumericExpr(child.dataType, "function gpu sum")

  // GENERAL WINDOW FUNCTION
  val internalSumForWindowDataType: DataType = resultType

  override lazy val windowInputProjection: Seq[Expression] = {
    if (child.dataType != internalSumForWindowDataType) {
      Seq(GpuCast(child, internalSumForWindowDataType, ansiMode = failOnErrorOverride)())
    } else {
      Seq(child)
    }
  }

  override def windowAggregation(
      inputs: Seq[(ColumnVector, Int)]): RollingAggregationOnColumn =
    RollingAggregation.sum().onColumn(inputs.head._2)

  private lazy val castOptions = if (failOnErrorOverride) {
    CastOptions.ARITH_ANSI_OPTIONS
  } else {
    CastOptions.DEFAULT_CAST_OPTIONS
  }

  override def windowOutput(result: ColumnVector): ColumnVector = {
    if (internalSumForWindowDataType != resultType) {
      GpuCast.doCast(result, internalSumForWindowDataType, resultType, castOptions)
    } else {
      result.incRefCount()
    }
  }

  // RUNNING WINDOW
  override def newFixer(): BatchedRunningWindowFixer =
    new SumBinaryFixer(resultType, failOnErrorOverride)

  override def groupByScanInputProjection(isRunningBatched: Boolean): Seq[Expression] =
    windowInputProjection

  override def groupByScanAggregation(
      isRunningBatched: Boolean): Seq[AggAndReplace[GroupByScanAggregation]] =
    Seq(AggAndReplace(GroupByScanAggregation.sum(), Some(ReplacePolicy.PRECEDING)))

  override def scanInputProjection(isRunningBatched: Boolean): Seq[Expression] =
    windowInputProjection

  override def scanAggregation(isRunningBatched: Boolean): Seq[AggAndReplace[ScanAggregation]] =
    Seq(AggAndReplace(ScanAggregation.sum(), Some(ReplacePolicy.PRECEDING)))

  override def scanCombine(isRunningBatched: Boolean, cols: Seq[ColumnVector]): ColumnVector = {
    if (internalSumForWindowDataType != resultType) {
      GpuCast.doCast(cols.head, internalSumForWindowDataType, resultType, castOptions)
    } else {
      cols.head.incRefCount()
    }
  }
}

/** Sum aggregation for non-decimal types */
case class GpuBasicSum(
    child: Expression,
    resultType: DataType,
    failOnErrorOverride: Boolean)
    extends GpuSum(child, resultType, failOnErrorOverride) {

  // SPARK-39190: snapshot Origin at construction so ANSI overflow errors retain SQL context.
  val capturedOrigin: Origin = origin

  val needsLongOverflowCheck: Boolean =
    failOnErrorOverride && GpuAnsi.needBasicOpOverflowCheck(resultType)
  require(!needsLongOverflowCheck || resultType == LongType,
    s"GpuBasicSum overflow check expects LongType resultType, got $resultType")

  override val internalSumForWindowDataType: DataType = {
    if (needsLongOverflowCheck) {
      // In order to be able to detect overflow errors we need to have a size that
      // can handle the sum without actually overflowing until we can check it.
      DecimalType(38, 0)
    } else {
      resultType
    }
  }

  private lazy val updateSumOverflow = new CudfSumOverflow(LongType)

  override lazy val updateAggregates: Seq[CudfAggregate] = if (needsLongOverflowCheck) {
    Seq(updateSumOverflow)
  } else {
    updateAggregatesImpl
  }

  override lazy val postUpdate: Seq[Expression] = if (needsLongOverflowCheck) {
    CurrentOrigin.withOrigin(capturedOrigin) {
      Seq(GpuExtractSumOverflow(updateSumOverflow.attr, LongType, nullOnOverflow = false,
        extOverflow = None, zeroOnEmpty = false))
    }
  } else {
    postUpdateImpl
  }

  private lazy val mergeSumOverflow = new CudfSumOverflow(LongType)

  override lazy val mergeAggregates: Seq[CudfAggregate] = if (needsLongOverflowCheck) {
    Seq(mergeSumOverflow)
  } else {
    mergeAggregatesImpl
  }

  override lazy val postMerge: Seq[Expression] = if (needsLongOverflowCheck) {
    CurrentOrigin.withOrigin(capturedOrigin) {
      Seq(GpuExtractSumOverflow(mergeSumOverflow.attr, LongType, nullOnOverflow = false,
        extOverflow = None, zeroOnEmpty = false))
    }
  } else {
    postMergeAttr
  }
}

abstract class GpuDecimalSum(
    child: Expression,
    dt: DecimalType,
    failOnErrorOverride: Boolean)
    extends GpuSum(child, dt, failOnErrorOverride) {
  private lazy val zeroDec = GpuLiteral(Decimal(0, dt.precision, dt.scale), dt)

  override lazy val initialValues: Seq[GpuLiteral] = {
    Seq(zeroDec, GpuLiteral(true, BooleanType))
  }

  // we need to cast to `resultType` here, since Spark is not widening types
  // as done before Spark 3.2.0. See CudfSum for more info.
  override lazy val inputProjection: Seq[Expression] = {
    // Spark tracks null columns through a second column isEmpty for decimal. So null values
    // are replaced with 0, and a separate boolean column for isNull is added
    Seq(GpuIf(GpuIsNull(child), zeroDec, GpuCast(child, dt)()), GpuIsNull(child))
  }

  protected lazy val updateIsEmpty: CudfAggregate = new CudfMin(BooleanType)

  override lazy val updateAggregates: Seq[CudfAggregate] = {
    Seq(updateSum, updateIsEmpty)
  }

  // Used for Decimal overflow detection
  protected lazy val isEmpty: AttributeReference = AttributeReference("isEmpty", BooleanType)()
  override lazy val aggBufferAttributes: Seq[AttributeReference] = {
    Seq(sum, isEmpty)
  }

  // SPARK-39190: snapshot the Origin at construction (driver-side, inside RapidsMeta's
  // `CurrentOrigin.withOrigin(wrapped.origin)` wrap so the SQL text is populated).  This val
  // survives the reflection-based plan reconstruction that resets `origin` to its default,
  // letting the lazy vals below propagate the SQL context to GpuCheckOverflowAfterSum.
  val capturedOrigin: Origin = origin

  override lazy val postUpdate: Seq[Expression] = CurrentOrigin.withOrigin(capturedOrigin) {
    if (failOnErrorOverride) {
      Seq(GpuCheckOverflowAfterSum(updateSum.attr, updateIsEmpty.attr, dt, !failOnErrorOverride),
        updateIsEmpty.attr)
    } else {
      Seq(updateSum.attr, updateIsEmpty.attr)
    }
  }

  override lazy val preMerge: Seq[Expression] = {
    Seq(sum, isEmpty, GpuIsNull(sum))
  }

  protected lazy val mergeIsEmpty: CudfAggregate = new CudfMin(BooleanType)
  protected lazy val mergeIsOverflow: CudfAggregate = new CudfMax(BooleanType)

  // To be able to do decimal overflow detection, we need a CudfSum that does **not** ignore nulls.
  // Cudf does not have such an aggregation, so for merge we have to work around that similar to
  // what happens with isEmpty
  override lazy val mergeAggregates: Seq[CudfAggregate] = {
    Seq(mergeSum, mergeIsEmpty, mergeIsOverflow)
  }

  override lazy val postMerge: Seq[Expression] = CurrentOrigin.withOrigin(capturedOrigin) {
    if (failOnErrorOverride) {
      Seq(
        GpuCheckOverflowAfterSum(mergeSum.attr, mergeIsEmpty.attr, dt, !failOnErrorOverride),
        mergeIsEmpty.attr)
    } else {
      Seq(
        GpuIf(mergeIsOverflow.attr, GpuLiteral.create(null, dt), mergeSum.attr),
        mergeIsEmpty.attr)
    }
  }

  override lazy val evaluateExpression: Expression = CurrentOrigin.withOrigin(capturedOrigin) {
    GpuCheckOverflowAfterSum(sum, isEmpty, dt, !failOnErrorOverride)
  }

  override def windowOutput(result: ColumnVector): ColumnVector = {
    // Check for overflow
    GpuCast.checkNFixDecimalBounds(result, dt, failOnErrorOverride)
  }

  override def scanCombine(isRunningBatched: Boolean, cols: Seq[ColumnVector]): ColumnVector = {
    // We do bounds checks if we are not going to use the running fixer and it is decimal
    // The fixer will do the bounds checks for us on the actual final values.
    if (!isRunningBatched) {
      // Check for overflow
      GpuCast.checkNFixDecimalBounds(cols.head, dt, failOnErrorOverride)
    } else {
      super.scanCombine(isRunningBatched, cols)
    }
  }
}

/** Sum aggregations for decimals up to and including DECIMAL64 */
case class GpuBasicDecimalSum(
    child: Expression,
    dt: DecimalType,
    failOnErrorOverride: Boolean)
    extends GpuDecimalSum(child, dt, failOnErrorOverride)

/**
 * Sum aggregations for DECIMAL128.
 *
 * Uses libcudf's native `SUM_OVERFLOW` aggregation (`CudfSumOverflow`), which performs a single
 * 128-bit sum with exact signed two's-complement wrap detection (`{sum: DECIMAL128, overflow:
 * BOOL8}`) in hash groupby, sort groupby, and ungrouped reductions. Decimal precision bounds
 * (`10^p - 1`) are validated in `GpuExtractSumOverflow` on merge and whenever a single update
 * batch can exceed `10^p - 1` (`GpuDecimalSumOverflow.needsUpdateDecimalBoundsCheck`) so
 * partial/merge buffers never leak out-of-range values (e.g., to CPU final merges).
 */
case class GpuDecimal128Sum(
    child: Expression,
    dt: DecimalType,
    failOnErrorOverride: Boolean,
    forceWindowSumToNotBeReplaced: Boolean)
    extends GpuDecimalSum(child, dt, failOnErrorOverride) with GpuReplaceWindowFunction {
  private lazy val childIsDecimal: Boolean =
    child.dataType.isInstanceOf[DecimalType]

  private lazy val childDecimalType: DecimalType =
    child.dataType.asInstanceOf[DecimalType]

  private lazy val needsDec128UpdateOverflowChecks: Boolean =
    childIsDecimal &&
        childDecimalType.precision > GpuDecimalSumOverflow.updateCutoffPrecision

  // For some operations we need to sum the higher digits in addition to the regular value so
  // we can detect overflow. This is the type of the higher digits SUM value.
  private lazy val higherDigitsCheckType: DecimalType = {
    DecimalType(dt.precision - GpuDecimalSumOverflow.updateCutoffPrecision, 0)
  }

  override lazy val inputProjection: Seq[Expression] = {
    // Pass nullable DECIMAL128 directly into CudfSumOverflow. An all-null group sets the parent
    // struct null mask in GroupBy (or a NULL sum child in Reduction), so `isEmpty` is derived via
    // `GpuIsSumOverflowEmpty` without materializing a separate `GpuIsNull(child)` column.
    if (child.dataType != dt) {
      Seq(GpuCast(child, dt)())
    } else {
      Seq(child)
    }
  }

  private lazy val updateSumOverflow = new CudfSumOverflow(dt)

  override lazy val updateAggregates: Seq[CudfAggregate] = Seq(updateSumOverflow)

  override lazy val postUpdate: Seq[Expression] = CurrentOrigin.withOrigin(capturedOrigin) {
    val checkBounds = GpuDecimalSumOverflow.needsUpdateDecimalBoundsCheck(child.dataType, dt)
    Seq(
      GpuExtractSumOverflow(updateSumOverflow.attr, dt,
        nullOnOverflow = !failOnErrorOverride, extOverflow = None, zeroOnEmpty = true,
        checkDecimalBounds = checkBounds),
      GpuIsSumOverflowEmpty(updateSumOverflow.attr))
  }

  private lazy val mergeSumOverflow = new CudfSumOverflow(dt)

  // To be able to do decimal overflow detection, we need a CudfSum that does **not** ignore nulls.
  // Cudf does not have such an aggregation, so for merge we have to work around that similar to
  // what happens with isEmpty
  override lazy val mergeAggregates: Seq[CudfAggregate] =
    Seq(mergeSumOverflow, mergeIsEmpty, mergeIsOverflow)

  override lazy val postMerge: Seq[Expression] = CurrentOrigin.withOrigin(capturedOrigin) {
    val extractExpr = GpuExtractSumOverflow(mergeSumOverflow.attr, dt,
      nullOnOverflow = !failOnErrorOverride, extOverflow = Some(mergeIsOverflow.attr),
      zeroOnEmpty = true, checkDecimalBounds = true)
    Seq(extractExpr, mergeIsEmpty.attr)
  }

  // Replacement Window Function
  override def shouldReplaceWindow(spec: GpuWindowSpecDefinition): Boolean = {
    // We only will replace this if we think an update will fail. In the cases where we can
    // handle a window function larger than a single batch, we already have merge overflow
    // detection enabled.
    !forceWindowSumToNotBeReplaced && needsDec128UpdateOverflowChecks
  }

  override def windowReplacement(spec: GpuWindowSpecDefinition): Expression = {
    // We need extra overflow checks for some larger decimal type. To do these checks we
    // extract the higher digits and SUM them separately to see if they would overflow.
    // If they do we know that the regular SUM also overflowed. If not we know that we can rely on
    // the existing overflow code to detect it.
    val regularSum = GpuWindowExpression(
      GpuSum(child, dt, failOnErrorOverride = failOnErrorOverride,
        forceWindowSumToNotBeReplaced = true),
      spec)
    val highOrderDigitsSum = GpuWindowExpression(
      GpuSum(
        GpuDecimalSumHighDigits(GpuCast(child, dt)(), child.dataType.asInstanceOf[DecimalType]),
        higherDigitsCheckType,
        failOnErrorOverride = failOnErrorOverride),
      spec)
    GpuIf(GpuIsNull(highOrderDigitsSum), GpuLiteral(null, dt), regularSum)
  }
}

/*
 * GpuPivotFirst is an aggregate function used in the second phase of a two phase pivot to do the
 * required rearrangement of values into pivoted form.
 *
 * For example on an input of
 * type | A | B
 * -----+--+--
 *   b | x | 1
 *   a | x | 2
 *   b | y | 3
 *
 * with type=groupbyKey, pivotColumn=A, valueColumn=B, and pivotColumnValues=[x,y]
 *
 * updateExpressions - In the partial_pivot stage, new columns are created based on
 * pivotColumnValues one for each of the aggregation. Last aggregation on these columns grouped by
 * `type` and convert into an array( as per Spark's expectation). Last aggregation(excluding nulls)
 * works here as there would be at most one entry in new columns when grouped by `type`.
 * After CudfLastExcludeNulls, the intermediate result would be
 *
 * type | x | y
 * -----+---+--
 *   b | 1 | 3
 *   a | 2 | null
 *
 *
 * mergeExpressions - this is the final pivot aggregation after shuffle. We do another `Last`
 * aggregation to merge the results. In this example all the data was combined in the
 * partial_pivot hash aggregation. So it didn't do anything in this stage.
 *
 * The final result would be:
 *
 * type | x |
 * -----+---+--
 *   b | 1 | 3
 *   a | 2 | null
 *
 * @param pivotColumn column that determines which output position to put valueColumn in.
 * @param valueColumn the column that is being rearranged.
 * @param pivotColumnValues the list of pivotColumn values in the order of desired output. Values
 *                          not listed here will be ignored.
 */
case class GpuPivotFirst(
  pivotColumn: Expression,
  valueColumn: Expression,
  pivotColumnValues: Seq[Any]) extends GpuAggregateFunction {

  private val valueDataType = valueColumn.dataType

  override lazy val initialValues: Seq[GpuLiteral] =
    Seq.fill(pivotColumnValues.length)(GpuLiteral(null, valueDataType))

  override lazy val inputProjection: Seq[Expression] = {
    val expr = pivotColumnValues.map(pivotColumnValue => {
      if (pivotColumnValue == null) {
        GpuIf(GpuIsNull(pivotColumn), valueColumn, GpuLiteral(null, valueDataType))
      } else {
        // Need to use an equal to comparison that is != when both values are NaN to be consistent
        // with Spark's inconsistency with regards to PivotFirst
        GpuIf(GpuEqualToNoNans(pivotColumn, GpuLiteral(pivotColumnValue, pivotColumn.dataType)),
          valueColumn, GpuLiteral(null, valueDataType))
      }
    })
    expr
  }

  private lazy val pivotColAttr = pivotColumnValues.map(pivotColumnValue => {
    // If `pivotColumnValue` is null, then create an AttributeReference for null column.
    if (pivotColumnValue == null) {
      AttributeReference(GpuLiteral(null, valueDataType).toString, valueDataType)()
    } else {
      AttributeReference(pivotColumnValue.toString, valueDataType)()
    }
  })

  override lazy val updateAggregates: Seq[CudfAggregate] =
    pivotColAttr.map(c => CudfNthLikeAggregate.newLastExcludeNulls(c.dataType))

  override lazy val mergeAggregates: Seq[CudfAggregate] =
    pivotColAttr.map(c => CudfNthLikeAggregate.newLastExcludeNulls(c.dataType))

  override lazy val evaluateExpression: Expression =
    GpuCreateArray(pivotColAttr, false)

  override lazy val aggBufferAttributes: Seq[AttributeReference] = pivotColAttr

  override val dataType: DataType = valueDataType
  override val nullable: Boolean = false
  override def children: Seq[Expression] = pivotColumn :: valueColumn :: Nil
}

case class GpuCount(children: Seq[Expression],
    failOnError: Boolean = SQLConf.get.ansiEnabled)
    extends GpuAggregateFunction
    with GpuBatchedRunningWindowWithFixer
    with GpuUnboundToUnboundWindowWithFixer
    with GpuAggregateWindowFunction
    with GpuRunningWindowFunction {
  override lazy val initialValues: Seq[GpuLiteral] = Seq(GpuLiteral(0L, LongType))

  // inputAttr
  override lazy val inputProjection: Seq[Expression] = Seq(children.head)

  private lazy val cudfCountUpdate = new CudfCount(IntegerType)

  override lazy val updateAggregates: Seq[CudfAggregate] = Seq(cudfCountUpdate)

  // Integer->Long before we are done with the update aggregate
  override lazy val postUpdate: Seq[Expression] = Seq(GpuCast(cudfCountUpdate.attr, dataType)())

  override lazy val mergeAggregates: Seq[CudfAggregate] = Seq(new CudfSum(dataType))

  // This is the spark API
  private lazy val count = AttributeReference("count", dataType)()
  override lazy val evaluateExpression: Expression = count
  override lazy val aggBufferAttributes: Seq[AttributeReference] = count :: Nil

  // Copied from Count
  override def nullable: Boolean = false
  override def dataType: DataType = LongType

  // GENERAL WINDOW FUNCTION
  // countDistinct is not supported for window functions in spark right now.
  // we could support it by doing an `Aggregation.nunique(false)`
  override lazy val windowInputProjection: Seq[Expression] = inputProjection
  override def windowAggregation(
      inputs: Seq[(ColumnVector, Int)]): RollingAggregationOnColumn =
    RollingAggregation.count(NullPolicy.EXCLUDE).onColumn(inputs.head._2)

  override def windowOutput(result: ColumnVector): ColumnVector = {
    // The output needs to be a long
    result.castTo(DType.INT64)
  }

  // RUNNING WINDOW
  override def newFixer(): BatchedRunningWindowFixer =
    new BatchedRunningWindowBinaryFixer(BinaryOp.ADD, "count")

  // Scan and group by scan do not support COUNT with nulls excluded.
  // one of them does not even support count at all, so we are going to SUM
  // ones and zeros based off of the validity
  override def groupByScanInputProjection(isRunningBatched: Boolean): Seq[Expression] = {
    // There can be only one child according to requirements for count right now
    require(children.length == 1)
    val child = children.head
    if (child.nullable) {
      Seq(GpuIf(GpuIsNull(child), GpuLiteral(0, IntegerType), GpuLiteral(1, IntegerType)))
    } else {
      Seq(GpuLiteral(1, IntegerType))
    }
  }

  override def groupByScanAggregation(
      isRunningBatched: Boolean): Seq[AggAndReplace[GroupByScanAggregation]] =
    Seq(AggAndReplace(GroupByScanAggregation.sum(), None))

  override def scanInputProjection(isRunningBatched: Boolean): Seq[Expression] =
    groupByScanInputProjection(isRunningBatched)

  override def scanAggregation(isRunningBatched: Boolean): Seq[AggAndReplace[ScanAggregation]] =
    Seq(AggAndReplace(ScanAggregation.sum(), None))

  override def scanCombine(isRunningBatched: Boolean, cols: Seq[ColumnVector]): ColumnVector =
    cols.head.castTo(DType.INT64)

  override def newUnboundedToUnboundedFixer: BatchedUnboundedToUnboundedWindowFixer =
    new CountUnboundedToUnboundedFixer(failOnError)

  // minPeriods should be 0.
  // Consider the following rows:
  //   v = [ 0, 1, 2, 3, 4, 5 ]
  // A `COUNT` window aggregation over (2, -1) should yield 0, not null,
  // for the first row.
  override def getMinPeriods: Int = 0
}

object GpuAverage {
  def apply(child: Expression, failOnError: Boolean): GpuAverage = {
    child.dataType match {
      case DecimalType.Fixed(p, s) =>
        val sumDataType = DecimalType.bounded(p + 10, s)
        if (sumDataType.precision > Decimal.MAX_LONG_DIGITS) {
          GpuDecimal128Average(child, sumDataType, failOnError)
        } else {
          GpuBasicDecimalAverage(child, sumDataType, failOnError)
        }
      case _ =>
        GpuBasicAverage(child, DoubleType, failOnError)
    }
  }
}

abstract class GpuAverage(child: Expression, sumDataType: DataType,
                          failOnError: Boolean) extends GpuAggregateFunction
    with GpuReplaceWindowFunction with Serializable {

  override lazy val inputProjection: Seq[Expression] = {
    // Replace the nulls with 0s in the SUM column because Spark does not protect against
    // nulls in the merge phase. It does this to be able to detect overflow errors in
    // decimal aggregations.  The null gets inserted back in with evaluateExpression where
    // a divide by 0 gets replaced with a null.
    val castedForSum = GpuCoalesce(Seq(
      GpuCast(child, sumDataType)(),
      GpuLiteral.default(sumDataType)))
    val forCount = GpuCast(GpuIsNotNull(child), LongType)()
    Seq(castedForSum, forCount)
  }

  override def filteredInputProjection(filter: Expression): Seq[Expression] = {
    inputProjection.map(e => GpuIf(filter, e, GpuLiteral.default(e.dataType)))
  }

  override lazy val initialValues: Seq[GpuLiteral] = Seq(
    GpuLiteral.default(sumDataType),
    GpuLiteral(0L, LongType))

  protected lazy val updateSum = new CudfSum(sumDataType)
  protected lazy val updateCount = new CudfSum(LongType)

  // The count input projection will need to be collected as a sum (of counts) instead of
  // counts (of counts) as the GpuIsNotNull o/p is casted to count=0 for null and 1 otherwise, and
  // the total count can be correctly evaluated only by summing them. eg. avg(col(null, 27))
  // should be 27, with count column projection as (0, 1) and total count for dividing the
  // average = (0 + 1) and not 2 which is the rowcount of the projected column.
  override lazy val updateAggregates: Seq[CudfAggregate] = Seq(updateSum, updateCount)

  protected lazy val sum: AttributeReference = AttributeReference("sum", sumDataType)()
  protected lazy val count: AttributeReference = AttributeReference("count", LongType)()
  override lazy val aggBufferAttributes: Seq[AttributeReference] = sum :: count :: Nil

  protected lazy val mergeSum = new CudfSum(sumDataType)
  protected lazy val mergeCount = new CudfSum(LongType)

  override lazy val mergeAggregates: Seq[CudfAggregate] = Seq(mergeSum, mergeCount)

  // NOTE: this sets `failOnErrorOverride=false` in `GpuDivide` to force it not to throw
  // divide-by-zero exceptions, even when ansi mode is enabled in Spark.
  // This is to conform with Spark's behavior in the Average aggregate function.
  override lazy val evaluateExpression: Expression =
      GpuDivide(sum, GpuCast(count, DoubleType)(), failOnError = false)()

  // Window
  // Replace average with SUM/COUNT. This lets us run average in running window mode without
  // recreating everything that would have to go into doing the SUM and the COUNT here.
  override def windowReplacement(spec: GpuWindowSpecDefinition): Expression = {
    val count = GpuWindowExpression(GpuCount(Seq(child)), spec)
    val sum = GpuWindowExpression(
      GpuSum(GpuCast(child, dataType)(), dataType, failOnErrorOverride = failOnError), spec)
    GpuDivide(sum, GpuCast(count, dataType)(), failOnError = false)()
  }

  // Copied from Average
  override def prettyName: String = "avg"
  override def children: Seq[Expression] = child :: Nil

  override def checkInputDataTypes(): TypeCheckResult =
    TypeUtilsShims.checkForNumericExpr(child.dataType, "function gpu average")

  override def nullable: Boolean = true

  override val dataType: DataType = DoubleType
}

case class GpuBasicAverage(child: Expression, dt: DataType, failOnError: Boolean)
  extends GpuAverage(child, dt, failOnError)

abstract class GpuDecimalAverageBase(child: Expression, sumDataType: DecimalType,
                                     failOnError: Boolean)
  extends GpuAverage(child, sumDataType, failOnError) {

  // SPARK-39190: snapshot Origin at construction so GpuCheckOverflow nodes built in the lazy
  // vals below inherit the SQL query context.  See GpuDecimalSum for the matching pattern.
  val capturedOrigin: Origin = origin

  override lazy val postUpdate: Seq[Expression] = CurrentOrigin.withOrigin(capturedOrigin) {
    Seq(GpuCheckOverflow(updateSum.attr, sumDataType, nullOnOverflow = !failOnError),
      updateCount.attr)
  }

  // To be able to do decimal overflow detection, we need a CudfSum that does **not** ignore nulls.
  // Cudf does not have such an aggregation, so for merge we have to work around that with an extra
  // isOverflow column.  We only do this for Decimal because that is the only one that can have a
  // null inserted as a part of overflow checks. Spark does this for all overflow columns.
  override lazy val preMerge: Seq[Expression] = Seq(sum, count, GpuIsNull(sum))

  protected lazy val mergeIsOverflow = new CudfMax(BooleanType)

  override lazy val mergeAggregates: Seq[CudfAggregate] = Seq(mergeSum, mergeCount, mergeIsOverflow)

  override lazy val postMerge: Seq[Expression] = CurrentOrigin.withOrigin(capturedOrigin) {
    Seq(
      GpuCheckOverflow(
        GpuIf(mergeIsOverflow.attr, GpuLiteral.create(null, sumDataType), mergeSum.attr),
            sumDataType, nullOnOverflow = !failOnError),
      mergeCount.attr)
  }

  // This is here to be bug for bug compatible with Spark. They round in the divide and then cast
  // the result to the final value. This loses some data in many cases and we need to be able to
  // match that. This bug appears to have been fixed in Spark 3.4.0.
  lazy val intermediateSparkDivideType = DecimalDivideChecks.calcOrigSparkOutputType(sumDataType,
    DecimalType.LongDecimal)

  override val dataType: DecimalType = child.dataType match {
    case DecimalType.Fixed(p, s) => DecimalType.bounded(p + 4, s + 4)
    case t => throw new IllegalStateException(s"child type $t is not DecimalType")
  }
}

case class GpuBasicDecimalAverage(child: Expression, dt: DecimalType, failOnError: Boolean)
    extends GpuDecimalAverage(child, dt, failOnError)

/**
 * Average aggregations for DECIMAL128.
 *
 * Uses libcudf's native `SUM_OVERFLOW` aggregation (`CudfSumOverflow`) for the intermediate
 * 128-bit sum with exact wrap detection, with decimal precision bounds validated in
 * `GpuExtractSumOverflow` on merge and whenever a single update batch can exceed `10^p - 1`.
 * See `GpuDecimal128Sum` for details.
 */
case class GpuDecimal128Average(
    child: Expression,
    dt: DecimalType,
    failOnError: Boolean)
    extends GpuDecimalAverage(child, dt, failOnError) {

  override lazy val inputProjection: Seq[Expression] = {
    val forSum = if (child.dataType != dt) {
      GpuCast(child, dt)()
    } else {
      child
    }
    val forCount = GpuCast(GpuIsNotNull(child), LongType)()
    Seq(forSum, forCount)
  }

  private lazy val updateSumOverflow = new CudfSumOverflow(dt)

  override lazy val updateAggregates: Seq[CudfAggregate] = Seq(updateSumOverflow, updateCount)

  override lazy val postUpdate: Seq[Expression] = CurrentOrigin.withOrigin(capturedOrigin) {
    // Normalize all-null groups to zero so preMerge's GpuIsNull(sum) only flags overflows.
    val checkBounds = GpuDecimalSumOverflow.needsUpdateDecimalBoundsCheck(child.dataType, dt)
    val sumExpr = GpuExtractSumOverflow(updateSumOverflow.attr, dt,
      nullOnOverflow = !failOnError, extOverflow = None, zeroOnEmpty = true,
      checkDecimalBounds = checkBounds)
    Seq(sumExpr, updateCount.attr)
  }

  private lazy val mergeSumOverflow = new CudfSumOverflow(dt)

  override lazy val mergeAggregates: Seq[CudfAggregate] =
    Seq(mergeSumOverflow, mergeCount, mergeIsOverflow)

  override lazy val postMerge: Seq[Expression] = CurrentOrigin.withOrigin(capturedOrigin) {
    val sumExpr = GpuExtractSumOverflow(mergeSumOverflow.attr, dt,
      nullOnOverflow = !failOnError, extOverflow = Some(mergeIsOverflow.attr),
      zeroOnEmpty = true, checkDecimalBounds = true)
    Seq(sumExpr, mergeCount.attr)
  }
}

/*
 * First/Last are "good enough" for the hash aggregate, and should only be used when we
 * want to collapse to a grouped key. The hash aggregate doesn't make guarantees on the
 * ordering of how batches are processed, so this is as good as picking any old function
 * (we picked max)
 *
 * These functions have an extra field they expect to be around in the aggregation buffer.
 * So this adds a "max" of that, and currently sends it to the GPU. The CPU version uses it
 * to check if the value was set (if we don't ignore nulls, valueSet is true, that's what we do
 * here).
 */
case class GpuFirst(child: Expression, ignoreNulls: Boolean)
  extends GpuAggregateFunction
  with GpuBatchedRunningWindowWithFixer
  with GpuAggregateWindowFunction
  with GpuDeterministicFirstLastCollectShim
  with ImplicitCastInputTypes
  with Serializable {

  private lazy val cudfFirst = AttributeReference("first", child.dataType)()
  private lazy val valueSet = AttributeReference("valueSet", BooleanType)()

  override lazy val inputProjection: Seq[Expression] =
    Seq(child, GpuLiteral(!ignoreNulls, BooleanType))

  private lazy val commonExpressions: Seq[CudfAggregate] = if (ignoreNulls) {
    Seq(CudfNthLikeAggregate.newFirstExcludeNulls(cudfFirst.dataType),
      CudfNthLikeAggregate.newFirstExcludeNulls(valueSet.dataType))
  } else {
    Seq(CudfNthLikeAggregate.newFirstIncludeNulls(cudfFirst.dataType),
      CudfNthLikeAggregate.newFirstIncludeNulls(valueSet.dataType))
  }

  // Expected input data type.
  override lazy val initialValues: Seq[GpuLiteral] = Seq(
    GpuLiteral(null, child.dataType),
    GpuLiteral(false, BooleanType))
  override lazy val updateAggregates: Seq[CudfAggregate] = commonExpressions
  override lazy val mergeAggregates: Seq[CudfAggregate] = commonExpressions
  override lazy val evaluateExpression: Expression = cudfFirst
  override lazy val aggBufferAttributes: Seq[AttributeReference] = cudfFirst :: valueSet :: Nil

  // Copied from First
  override def inputTypes: Seq[AbstractDataType] = Seq(AnyDataType, BooleanType)
  override def children: Seq[Expression] = child :: Nil
  override def nullable: Boolean = true
  override def dataType: DataType = child.dataType
  override def toString: String = s"gpufirst($child)${if (ignoreNulls) " ignore nulls"}"

  override def checkInputDataTypes(): TypeCheckResult = {
    val defaultCheck = super.checkInputDataTypes()
    if (defaultCheck.isFailure) {
      defaultCheck
    } else {
      TypeCheckSuccess
    }
  }

  // GENERAL WINDOW FUNCTION
  override lazy val windowInputProjection: Seq[Expression] = inputProjection
  override def windowAggregation(
      inputs: Seq[(ColumnVector, Int)]): RollingAggregationOnColumn =
    RollingAggregation.nth(0, if (ignoreNulls) NullPolicy.EXCLUDE else NullPolicy.INCLUDE)
        .onColumn(inputs.head._2)

  override def newFixer(): BatchedRunningWindowFixer =
    new FirstRunningWindowFixer(ignoreNulls)
}

case class GpuLast(child: Expression, ignoreNulls: Boolean)
  extends GpuAggregateFunction
  with GpuBatchedRunningWindowWithFixer
  with GpuAggregateWindowFunction
  with GpuDeterministicFirstLastCollectShim
  with ImplicitCastInputTypes
  with Serializable {

  private lazy val cudfLast = AttributeReference("last", child.dataType)()
  private lazy val valueSet = AttributeReference("valueSet", BooleanType)()

  override lazy val inputProjection: Seq[Expression] =
    Seq(child, GpuLiteral(!ignoreNulls, BooleanType))

  private lazy val commonExpressions: Seq[CudfAggregate] = if (ignoreNulls) {
    Seq(CudfNthLikeAggregate.newLastExcludeNulls(cudfLast.dataType),
      CudfNthLikeAggregate.newLastExcludeNulls(valueSet.dataType))
  } else {
    Seq(CudfNthLikeAggregate.newLastIncludeNulls(cudfLast.dataType),
      CudfNthLikeAggregate.newLastIncludeNulls(valueSet.dataType))
  }

  override lazy val initialValues: Seq[GpuLiteral] = Seq(
    GpuLiteral(null, child.dataType),
    GpuLiteral(false, BooleanType))
  override lazy val updateAggregates: Seq[CudfAggregate] = commonExpressions
  override lazy val mergeAggregates: Seq[CudfAggregate] = commonExpressions
  override lazy val evaluateExpression: Expression = cudfLast
  override lazy val aggBufferAttributes: Seq[AttributeReference] = cudfLast :: valueSet :: Nil

  // Copied from Last
  override def inputTypes: Seq[AbstractDataType] = Seq(AnyDataType, BooleanType)
  override def children: Seq[Expression] = child :: Nil
  override def nullable: Boolean = true
  override def dataType: DataType = child.dataType
  override def toString: String = s"gpulast($child)${if (ignoreNulls) " ignore nulls"}"

  override def checkInputDataTypes(): TypeCheckResult = {
    val defaultCheck = super.checkInputDataTypes()
    if (defaultCheck.isFailure) {
      defaultCheck
    } else {
      TypeCheckSuccess
    }
  }

  // GENERAL WINDOW FUNCTION
  override lazy val windowInputProjection: Seq[Expression] = inputProjection
  override def windowAggregation(
      inputs: Seq[(ColumnVector, Int)]): RollingAggregationOnColumn =
    RollingAggregation.nth(-1, if (ignoreNulls) NullPolicy.EXCLUDE else NullPolicy.INCLUDE)
        .onColumn(inputs.head._2)

  override def newFixer(): BatchedRunningWindowFixer = new LastRunningWindowFixer(ignoreNulls)
}

case class GpuNthValue(child: Expression, offset: Expression, ignoreNulls: Boolean)
  extends GpuAggregateWindowFunction
        with GpuBatchedRunningWindowWithFixer  // Only if the N == 1.
        with ImplicitCastInputTypes
        with Serializable {

  // offset is foldable, get value as Spark does
  private lazy val offsetVal = offset.eval().asInstanceOf[Int]

  // Copied from First
  override def inputTypes: Seq[AbstractDataType] = Seq(AnyDataType, BooleanType)
  override def children: Seq[Expression] = child :: Nil
  override def nullable: Boolean = true
  override def dataType: DataType = child.dataType
  override def toString: String = s"gpu_nth_value($child, $offset)" +
      s"${if (ignoreNulls) " ignore nulls"}"

  override def checkInputDataTypes(): TypeCheckResult = {
    val defaultCheck = super.checkInputDataTypes()
    if (defaultCheck.isFailure) {
      defaultCheck
    } else {
      TypeCheckSuccess
    }
  }

  // GENERAL WINDOW FUNCTION
  override lazy val windowInputProjection: Seq[Expression] =
    Seq(child)

  override def windowAggregation(
      inputs: Seq[(ColumnVector, Int)]): RollingAggregationOnColumn =
    RollingAggregation.nth(offsetVal - 1,
      if (ignoreNulls) NullPolicy.EXCLUDE else NullPolicy.INCLUDE)
        .onColumn(inputs.head._2)

  private[this] def getN: Option[Int] = GpuOverrides.extractLit(offset) match {
    // Only Integer literals are supported for N.
    case Some(Literal(value: Int, IntegerType)) => Some(value)
    case _ => None
  }

  override def canFixUp: Boolean = {
    getN match {
      case Some(1)  => true // First is supported.
      case Some(-1) => true // Last is also supported.
      case _ => false // No other index is currently supported for fixup.
    }
  }

  override def newFixer(): BatchedRunningWindowFixer = {
    assert(canFixUp, "NthValue fixup cannot be done when offset != 1.")
    getN match {
      case Some(1) => new FirstRunningWindowFixer(ignoreNulls)
      case _ => new LastRunningWindowFixer(ignoreNulls)
    }
  }
}

trait GpuCollectBase
  extends GpuAggregateFunction
  with GpuDeterministicFirstLastCollectShim
  with GpuAggregateWindowFunction {

  def child: Expression
  protected def arrayContainsNull: Boolean = false

  /**
   * Element type stored in the aggregation buffer. Defaults to the result element type.
   * Spark 4.2+ CollectSet overrides this for float/double to store normalized bit keys.
   */
  protected def bufferElementType: DataType = child.dataType

  protected final def bufferDataType: DataType =
    ArrayType(bufferElementType, containsNull = arrayContainsNull)

  override def nullable: Boolean = false

  override def dataType: DataType = ArrayType(child.dataType, containsNull = arrayContainsNull)

  override def children: Seq[Expression] = child :: Nil

  // WINDOW FUNCTION
  override lazy val windowInputProjection: Seq[Expression] = Seq(child)

  override lazy val initialValues: Seq[Expression] = {
    Seq(GpuLiteral.create(new GenericArrayData(Array.empty[Any]), bufferDataType))
  }

  override lazy val inputProjection: Seq[Expression] = Seq(child)

  protected final lazy val outputBuf: AttributeReference =
    AttributeReference("inputBuf", bufferDataType)()
}

/**
 * Collects and returns a list of non-unique elements.
 *
 * The two 'offset' parameters are not used by GPU version, but are here for the compatibility
 * with the CPU version and automated checks.
 */
case class GpuCollectList(
    child: Expression,
    mutableAggBufferOffset: Int = 0,
    inputAggBufferOffset: Int = 0,
    ignoreNulls: Boolean = true)
    extends GpuCollectBase {

  private lazy val nullPolicy: NullPolicy =
    if (ignoreNulls) NullPolicy.EXCLUDE else NullPolicy.INCLUDE

  override protected def arrayContainsNull: Boolean = !ignoreNulls

  override lazy val updateAggregates: Seq[CudfAggregate] =
    Seq(new CudfCollectList(dataType, nullPolicy))
  override lazy val mergeAggregates: Seq[CudfAggregate] = Seq(new CudfMergeLists(dataType))
  override lazy val evaluateExpression: Expression = outputBuf
  override def aggBufferAttributes: Seq[AttributeReference] = outputBuf :: Nil

  override def prettyName: String = "collect_list"

  override def windowAggregation(
      inputs: Seq[(ColumnVector, Int)]): RollingAggregationOnColumn =
    RollingAggregation.collectList(nullPolicy).onColumn(inputs.head._2)

  // minPeriods should be 0.
  // Consider the following rows: v = [ 0, 1, 2, 3, 4, 5 ]
  // A `COLLECT_LIST` window aggregation over (2, -1) should yield an empty array [],
  // not null, for the first row.
  override def getMinPeriods: Int = 0
}

/**
 * Collects and returns a set of unique elements.
 *
 * The two 'offset' parameters are not used by GPU version, but are here for the compatibility
 * with the CPU version and automated checks.
 *
 * On Spark 4.2+, CollectSet stores float/double aggregation buffers as normalized bit patterns
 * (INT/LONG) so HashSet can treat NaNs and signed zeros as equal. GPU CollectSet mirrors that
 * by normalizing and bit-keying in [[inputProjection]], so mixed CPU/GPU aggregate stages share
 * the same buffer layout without host-side per-row float↔bits converters.
 */
case class GpuCollectSet(
    child: Expression,
    mutableAggBufferOffset: Int = 0,
    inputAggBufferOffset: Int = 0,
    ignoreNulls: Boolean = true)
    extends GpuCollectBase with GpuUnboundedToUnboundedWindowAgg {

  private lazy val nullPolicy: NullPolicy =
    if (ignoreNulls) NullPolicy.EXCLUDE else NullPolicy.INCLUDE

  override protected def arrayContainsNull: Boolean = !ignoreNulls

  // Spark 4.2+ float/double buffers use normalized bit keys (see TypeUtilsShims).
  override protected def bufferElementType: DataType =
    TypeUtilsShims.collectSetCpuBufferElementType(child.dataType)

  private lazy val useNormalizedBitKeys: Boolean = bufferElementType != child.dataType

  // Bit-key inputProjection is incompatible with GpuUnboundedToUnboundedAggWindowExec, which only
  // accepts BoundReference/Literal projections and never applies evaluateExpression. Keep the
  // Spark 4.2+ float/double path on regular GpuWindowExec (windowInputProjection + rolling).
  override def supportsUnboundedToUnboundedWindowExec: Boolean = !useNormalizedBitKeys

  override lazy val inputProjection: Seq[Expression] = {
    if (useNormalizedBitKeys) {
      Seq(GpuCollectSetNormalizedBitKey(child))
    } else {
      Seq(child)
    }
  }

  // Window collect_set emits the result array directly from rolling aggregation, so normalize
  // floats in-place rather than switching the window input to bit keys.
  override lazy val windowInputProjection: Seq[Expression] = {
    if (useNormalizedBitKeys) {
      Seq(GpuNormalizeNaNAndZero(child))
    } else {
      Seq(child)
    }
  }

  override lazy val updateAggregates: Seq[CudfAggregate] =
    Seq(new CudfCollectSet(bufferDataType, nullPolicy))
  override lazy val mergeAggregates: Seq[CudfAggregate] = Seq(new CudfMergeSets(bufferDataType))
  override lazy val evaluateExpression: Expression =
    if (useNormalizedBitKeys) GpuCollectSetBitKeysToValues(outputBuf) else outputBuf

  override def aggBufferAttributes: Seq[AttributeReference] = outputBuf :: Nil

  override def prettyName: String = "collect_set"

  // Spark handles NaN's equality by different way for non-nested float/double and float/double
  // in nested types. When we use non-nested versions of floats and doubles, NaN values are
  // considered unequal, but when we collect sets of nested versions, NaNs are considered equal
  // on the CPU. Spark 4.2 changed non-nested NaNs to be equal too, so use a shim helper here.
  override def windowAggregation(
      inputs: Seq[(ColumnVector, Int)]): RollingAggregationOnColumn = child.dataType match {
    case FloatType | DoubleType =>
      RollingAggregation.collectSet(nullPolicy, NullEquality.EQUAL,
        TypeUtilsShims.collectSetFloatNanEquality).onColumn(inputs.head._2)
    case _ =>
      RollingAggregation.collectSet(nullPolicy, NullEquality.EQUAL,
        NaNEquality.ALL_EQUAL).onColumn(inputs.head._2)
  }

  // minPeriods should be 0.
  // Consider the following rows: v = [ 0, 1, 2, 3, 4, 5 ]
  // A `COLLECT_SET` window aggregation over (2, -1) should yield an empty array [],
  // not null, for the first row.
  override def getMinPeriods: Int = 0
}

/**
 * Normalize float/double and bit-cast to the Spark 4.2 CollectSet buffer key type
 * (Float -> Int, Double -> Long). Uses cuDF normalizeNANsAndZeros (same as
 * [[GpuNormalizeNaNAndZero]]) for NaN payload and signed-zero canonicalization.
 */
case class GpuCollectSetNormalizedBitKey(child: Expression) extends GpuUnaryExpression {
  override def dataType: DataType = {
    val keyType = TypeUtilsShims.collectSetCpuBufferElementType(child.dataType)
    if (keyType == child.dataType) {
      throw new IllegalStateException(
        s"CollectSet bit-key conversion only applies when buffer keys differ, found $keyType")
    }
    keyType
  }

  override def doColumnar(input: GpuColumnVector): ColumnVector = {
    withResource(input.getBase.normalizeNANsAndZeros()) { normalized =>
      val bitsType = GpuColumnVector.getNonNestedRapidsType(dataType)
      withResource(normalized.bitCastTo(bitsType)) { bits =>
        bits.copyToColumnVector()
      }
    }
  }
}

/**
 * Convert a CollectSet aggregation buffer of normalized bit keys back to float/double values.
 * Int keys -> Float, Long keys -> Double.
 */
case class GpuCollectSetBitKeysToValues(child: Expression) extends GpuUnaryExpression {
  override def dataType: DataType = child.dataType match {
    case ArrayType(IntegerType, containsNull) => ArrayType(FloatType, containsNull)
    case ArrayType(LongType, containsNull) => ArrayType(DoubleType, containsNull)
    case t =>
      throw new IllegalStateException(
        s"CollectSet bit-key buffer must be ArrayType(IntegerType|LongType), found $t")
  }

  override def doColumnar(input: GpuColumnVector): ColumnVector = {
    val list = input.getBase
    withResource(list.getChildColumnView(0)) { bitsView =>
      val outDType = bitsView.getType match {
        case DType.INT32 => DType.FLOAT32
        case DType.INT64 => DType.FLOAT64
        case t => throw new IllegalStateException(s"Unexpected CollectSet bit-key cudf type $t")
      }
      withResource(bitsView.bitCastTo(outDType)) { valuesView =>
        withResource(list.replaceListChild(valuesView)) { replaced =>
          replaced.copyToColumnVector()
        }
      }
    }
  }
}

/**
 * Base class for overriding standard deviation and variance aggregations.
 * This is also a GPU-based implementation of 'CentralMomentAgg' aggregation class in Spark with
 * the fixed 'momentOrder' variable set to '2'.
 */
abstract class GpuM2(child: Expression, nullOnDivideByZero: Boolean)
  extends GpuAggregateFunction with ImplicitCastInputTypes with Serializable {

  override def children: Seq[Expression] = Seq(child)

  override def dataType: DataType = DoubleType

  override def nullable: Boolean = true

  override def inputTypes: Seq[AbstractDataType] = Seq(NumericType)

  protected def divideByZeroEvalResult: Expression =
    GpuLiteral(if (nullOnDivideByZero) null else Double.NaN, DoubleType)

  override lazy val initialValues: Seq[GpuLiteral] =
    Seq(GpuLiteral(0.0), GpuLiteral(0.0), GpuLiteral(0.0))

  override lazy val inputProjection: Seq[Expression] = Seq(child, child, child)

  // cudf aggregates
  lazy val cudfCountN: CudfAggregate = new CudfCount(IntegerType)
  lazy val cudfMean: CudfMean = new CudfMean
  lazy val cudfM2: CudfM2 = new CudfM2

  // For local update, we need to compute all 3 aggregates: n, avg, m2.
  override lazy val updateAggregates: Seq[CudfAggregate] = Seq(cudfCountN, cudfMean, cudfM2)

  // We copy the `bufferN` attribute and stomp on the type as Integer here, because we only
  // have its values are of Integer type. However,we want to output `DoubleType` to match
  // with Spark so we need to cast it to `DoubleType`.
  //
  // In the future, when we make CudfM2 aggregate outputs all the buffers at once,
  // we need to make sure that bufferN is a LongType.
  //
  // Note that our avg and m2 outputs are nullable while Spark's
  // corresponding buffers require them to be non-nullable.
  // As such, we need to convert those nulls into Double(0.0) in the postUpdate step.
  // This will not affect the outcome of the merge step.
  override lazy val postUpdate: Seq[Expression] = {
    val bufferAvgNoNulls = GpuCoalesce(Seq(cudfMean.attr, GpuLiteral(0.0, DoubleType)))
    val bufferM2NoNulls = GpuCoalesce(Seq(cudfM2.attr, GpuLiteral(0.0, DoubleType)))
    GpuCast(cudfCountN.attr, DoubleType)() :: bufferAvgNoNulls :: bufferM2NoNulls :: Nil
  }

  protected lazy val bufferN: AttributeReference =
    AttributeReference("n", DoubleType, nullable = false)()
  protected lazy val bufferAvg: AttributeReference =
    AttributeReference("avg", DoubleType, nullable = false)()
  protected lazy val bufferM2: AttributeReference =
    AttributeReference("m2", DoubleType, nullable = false)()

  override lazy val aggBufferAttributes: Seq[AttributeReference] =
    bufferN :: bufferAvg :: bufferM2 :: Nil

  // Before merging we have 3 columns and we need to combine them into a structs column.
  override lazy val preMerge: Seq[Expression] = {
    val childrenWithNames =
      GpuLiteral("n", StringType) :: bufferN ::
        GpuLiteral("avg", StringType) :: bufferAvg ::
        GpuLiteral("m2", StringType) :: bufferM2 :: Nil
    GpuCreateNamedStruct(childrenWithNames) :: Nil
  }

  private lazy val mergeM2 = new CudfMergeM2
  override lazy val mergeAggregates: Seq[CudfAggregate] = Seq(mergeM2)

  // The postMerge step needs to extract 3 columns (n, avg, m2) from the structs column
  // output from the merge step.
  override lazy val postMerge: Seq[Expression] = Seq(
    GpuGetStructField(mergeM2.attr, 0),
    GpuCoalesce(Seq(GpuGetStructField(mergeM2.attr, 1),
      GpuLiteral(0.0, DoubleType))),
    GpuCoalesce(Seq(GpuGetStructField(mergeM2.attr, 2),
      GpuLiteral(0.0, DoubleType))))
}

case class GpuStddevPop(child: Expression, nullOnDivideByZero: Boolean)
  extends GpuM2(child, nullOnDivideByZero) {

  override lazy val evaluateExpression: Expression = {
    // stddev_pop = sqrt(m2 / n).
    val stddevPop = GpuSqrt(GpuDivide(bufferM2, bufferN, failOnError = false)())

    // Set nulls for the rows where n == 0.
    GpuIf(GpuEqualTo(bufferN, GpuLiteral(0.0)), GpuLiteral(null, DoubleType), stddevPop)
  }

  override def prettyName: String = "stddev_pop"
}

case class WindowStddevSamp(
    child: Expression,
    nullOnDivideByZero: Boolean)
    extends GpuAggregateWindowFunction {

  override def dataType: DataType = DoubleType
  override def children: Seq[Expression] = Seq(child)
  override def nullable: Boolean = true

  /**
   * Using child references, define the shape of the vectors sent to the window operations
   */
  override val windowInputProjection: Seq[Expression] = Seq(child)

  override def windowAggregation(inputs: Seq[(ColumnVector, Int)]): RollingAggregationOnColumn = {
    RollingAggregation.standardDeviation().onColumn(inputs.head._2)
  }
}

case class GpuStddevSamp(child: Expression, nullOnDivideByZero: Boolean)
    extends GpuM2(child, nullOnDivideByZero) with GpuReplaceWindowFunction {

  override lazy val evaluateExpression: Expression = {
    // stddev_samp = sqrt(m2 / (n - 1.0)).
    val stddevSamp =
      GpuSqrt(GpuDivide(bufferM2, GpuSubtract(bufferN, GpuLiteral(1.0), failOnError = false)(),
        failOnError = false)())

    // Set nulls for the rows where n == 0, and set nulls (or NaN) for the rows where n == 1.
    GpuIf(GpuEqualTo(bufferN, GpuLiteral(1.0)), divideByZeroEvalResult,
      GpuIf(GpuEqualTo(bufferN, GpuLiteral(0.0)), GpuLiteral(null, DoubleType), stddevSamp))
  }

  override def prettyName: String = "stddev_samp"

  override def windowReplacement(spec: GpuWindowSpecDefinition): Expression = {
    // calculate n
    val count = GpuCast(GpuWindowExpression(GpuCount(Seq(child)), spec), DoubleType)()
    val stddev = GpuWindowExpression(WindowStddevSamp(child, nullOnDivideByZero), spec)
    // if (n == 0.0)
    GpuIf(GpuEqualTo(count, GpuLiteral(0.0)),
      // return null
      GpuLiteral(null, DoubleType),
      // else if (n == 1.0)
      GpuIf(GpuEqualTo(count, GpuLiteral(1.0)),
        // return divideByZeroEval
        divideByZeroEvalResult,
        // else return stddev
        stddev))
  }
}

case class GpuVariancePop(child: Expression, nullOnDivideByZero: Boolean)
  extends GpuM2(child, nullOnDivideByZero) {

  override lazy val evaluateExpression: Expression = {
    // var_pop = m2 / n.
    val varPop = GpuDivide(bufferM2, bufferN, failOnError = false)()

    // Set nulls for the rows where n == 0.
    GpuIf(GpuEqualTo(bufferN, GpuLiteral(0.0)), GpuLiteral(null, DoubleType), varPop)
  }

  override def prettyName: String = "var_pop"
}

case class GpuVarianceSamp(child: Expression, nullOnDivideByZero: Boolean)
  extends GpuM2(child, nullOnDivideByZero) {

  override lazy val evaluateExpression: Expression = {
    // var_samp = m2 / (n - 1.0).
    val varSamp = GpuDivide(bufferM2, GpuSubtract(bufferN, GpuLiteral(1.0), failOnError = false)(),
      failOnError = false)()

    // Set nulls for the rows where n == 0, and set nulls (or NaN) for the rows where n == 1.
    GpuIf(GpuEqualTo(bufferN, GpuLiteral(1.0)), divideByZeroEvalResult,
      GpuIf(GpuEqualTo(bufferN, GpuLiteral(0.0)), GpuLiteral(null, DoubleType), varSamp))
  }

  override def prettyName: String = "var_samp"
}

case class GpuReplaceNullmask(
    input: Expression,
    mask: Expression) extends GpuExpression with ShimExpression {

  override def dataType: DataType = input.dataType
  override def nullable: Boolean = mask.nullable
  override def children: Seq[Expression] = Seq(input, mask)

  override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
    val maskColumnNullity = withResource(mask.columnarEval(batch)) { maskColumn =>
      maskColumn.getBase.isNull
    }
    val res = withResource(GpuScalar.from(null, dataType)) { nullScalar =>
      withResource(maskColumnNullity) { _ =>
        withResource(input.columnarEval(batch)) { inputColumn =>
          maskColumnNullity.ifElse(nullScalar, inputColumn.getBase)
        }
      }
    }
    GpuColumnVector.from(res, dataType)
  }
}

object CudfMaxMinBy {
  val KEY_ORDERING: String = "_key_ordering"
  val KEY_VALUE: String = "_key_value"
}

abstract class CudfMaxMinByAggregate(
    orderingType: DataType,
    valueType: DataType) extends CudfAggregate {

  protected val reductionAggregation: ReductionAggregation

  override lazy val reductionAggregate: cudf.ColumnVector => cudf.Scalar = col => {
    if (col.getNullCount == col.getRowCount) { // all nulls
      GpuScalar.from(null, dataType)
    } else {
      col.reduce(reductionAggregation)
    }
  }

  override val dataType: DataType = StructType(Seq(
    StructField(CudfMaxMinBy.KEY_ORDERING, orderingType),
    StructField(CudfMaxMinBy.KEY_VALUE, valueType)))
}

class CudfMaxBy(valueType: DataType, orderingType: DataType)
  extends CudfMaxMinByAggregate(orderingType, valueType) {

  override val name: String = "CudfMaxBy"
  override lazy val groupByAggregate: GroupByAggregation = GroupByAggregation.max()
  override lazy val reductionAggregation: ReductionAggregation = ReductionAggregation.max()
}

class CudfMinBy(valueType: DataType, orderingType: DataType)
  extends CudfMaxMinByAggregate(orderingType, valueType) {

  override val name: String = "CudfMinBy"
  override lazy val groupByAggregate: GroupByAggregation = GroupByAggregation.min()
  override lazy val reductionAggregation: ReductionAggregation = ReductionAggregation.min()
}

abstract class GpuMaxMinByBase(valueExpr: Expression, orderingExpr: Expression)
  extends GpuAggregateFunction with Serializable {

  protected val cudfMaxMinByAggregate: CudfAggregate

  private lazy val bufferOrdering: AttributeReference =
    AttributeReference("ordering", orderingExpr.dataType)()

  private lazy val bufferValue: AttributeReference =
    AttributeReference("value", valueExpr.dataType)()

  // Cudf allows only one column as input, so wrap value and ordering columns by
  // a struct before just going into cuDF.
  private def createStructExpression(order: Expression, value: Expression): Expression =
    GpuReplaceNullmask(
      GpuCreateNamedStruct(Seq(
        GpuLiteral(CudfMaxMinBy.KEY_ORDERING, StringType), order,
        GpuLiteral(CudfMaxMinBy.KEY_VALUE, StringType), value)),
      order)

  // Extract the value and ordering columns from cuDF results
  // to match the expectation of Spark.
  private def extractChildren: Seq[Expression] = Seq(
    GpuGetStructField(cudfMaxMinByAggregate.attr, 1, Some(CudfMaxMinBy.KEY_VALUE)),
    GpuGetStructField(cudfMaxMinByAggregate.attr, 0, Some(CudfMaxMinBy.KEY_ORDERING))
  )

  override lazy val initialValues: Seq[Expression] = Seq(
    GpuLiteral(null, valueExpr.dataType), GpuLiteral(null, orderingExpr.dataType))

  override lazy val inputProjection: Seq[Expression] = Seq(
    createStructExpression(orderingExpr, valueExpr))
  override lazy val updateAggregates: Seq[CudfAggregate] = Seq(cudfMaxMinByAggregate)
  override lazy val postUpdate: Seq[Expression] = extractChildren

  override lazy val preMerge: Seq[Expression] = Seq(
    createStructExpression(bufferOrdering, bufferValue))
  override lazy val mergeAggregates: Seq[CudfAggregate] = Seq(cudfMaxMinByAggregate)
  override lazy val postMerge: Seq[Expression] = extractChildren

  override lazy val evaluateExpression: Expression = bufferValue

  override def aggBufferAttributes: Seq[AttributeReference] = Seq(bufferValue, bufferOrdering)

  override def children: Seq[Expression] = Seq(valueExpr, orderingExpr)

  override def nullable: Boolean = true

  // Return data type.
  override def dataType: DataType = valueExpr.dataType
}

case class GpuMaxBy(valueExpr: Expression, orderingExpr: Expression)
  extends GpuMaxMinByBase(valueExpr, orderingExpr) {

  override def prettyName: String = "max_by"

  override protected lazy val cudfMaxMinByAggregate: CudfAggregate =
    new CudfMaxBy(valueExpr.dataType, orderingExpr.dataType)
}

case class GpuMinBy(valueExpr: Expression, orderingExpr: Expression)
  extends GpuMaxMinByBase(valueExpr, orderingExpr) {

  override def prettyName: String = "min_by"

  override protected lazy val cudfMaxMinByAggregate: CudfAggregate =
    new CudfMinBy(valueExpr.dataType, orderingExpr.dataType)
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

abstract class GpuBitAggregate(child: Expression) extends GpuAggregateFunction with Serializable {
  override def nullable: Boolean = true

  override def dataType: DataType = child.dataType

  override def children: Seq[Expression] = Seq(child)

  protected def cudfBitAgg: CudfAggregate

  protected final lazy val outputBuf: AttributeReference =
    AttributeReference("bitwiseAgg", dataType)()

  override lazy val aggBufferAttributes: Seq[AttributeReference] = outputBuf :: Nil
  override lazy val initialValues: Seq[GpuLiteral] = Seq(GpuLiteral(null, dataType))
  override lazy val inputProjection: Seq[Expression] = Seq(child)
  override lazy val updateAggregates: Seq[CudfAggregate] = Seq(cudfBitAgg)
  override lazy val mergeAggregates: Seq[CudfAggregate] = Seq(cudfBitAgg)
  override lazy val evaluateExpression: Expression = outputBuf
}

case class GpuBitAndAgg(child: Expression) extends GpuBitAggregate(child) {
  override def cudfBitAgg = new CudfBitAndAgg(dataType)

  override def prettyName: String = "bit_and"
}

case class GpuBitOrAgg(child: Expression) extends GpuBitAggregate(child) {
  override def cudfBitAgg = new CudfBitOrAgg(dataType)

  override def prettyName: String = "bit_or"
}

case class GpuBitXorAgg(child: Expression) extends GpuBitAggregate(child) {
  override def cudfBitAgg = new CudfBitXorAgg(dataType)

  override def prettyName: String = "bit_xor"
}
