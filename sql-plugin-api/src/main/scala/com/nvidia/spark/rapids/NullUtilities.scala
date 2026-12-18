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

import ai.rapids.cudf.{BinaryOp, ColumnVector, ColumnView}

object NullUtilities {
  /**
   * Return a null row at "i" if either "dataCol[i]" or "nullFlagCol[i]" are null, otherwise
   * return the row from the "dataCol".
   */
  def mergeNulls(dataCol: ColumnVector, nullFlagCol: ColumnView): ColumnVector = {
    dataCol.mergeAndSetValidity(BinaryOp.BITWISE_AND, nullFlagCol)
  }

  /**
   * Return a null row at "i" if either "dataCol[i]", "nullFlagCol1[i]" or "nullFlagCol2[i]"
   * are null, otherwise return the row from the "dataCol".
   */
  def mergeNulls(dataCol: ColumnVector,
                 nullFlagCol1: ColumnView,
                 nullFlagCol2: ColumnView): ColumnVector = {
    dataCol.mergeAndSetValidity(BinaryOp.BITWISE_AND, nullFlagCol1, nullFlagCol2)
  }
}
