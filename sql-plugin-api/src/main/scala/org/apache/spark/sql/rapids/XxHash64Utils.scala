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

package org.apache.spark.sql.rapids

import org.apache.spark.sql.types._

object XxHash64Utils {
  // Mirrors Hash.MAX_STACK_DEPTH from spark-rapids-jni (hash.hpp).
  // Duplicated here to avoid triggering JNI native library loading during
  // Driver-side plan conversion (see github.com/NVIDIA/spark-rapids/issues/14184).
  val MAX_STACK_DEPTH: Int = 8

  /**
   * Compute the max stack size that `inputType` will use,
   * refer to the function `check_nested_depth` in src/main/cpp/src/xxhash64.cu
   * in spark-rapids-jni repo.
   * Note:
   * - This should be sync with `check_nested_depth`
   * - Map in cuDF is list of struct
   *
   * @param inputType the input type
   * @return the max stack size that inputType will use for this input type.
   */
  def computeMaxStackSize(inputType: DataType): Int = {
    inputType match {
      case ArrayType(c: StructType, _) => 1 + computeMaxStackSize(c)
      case ArrayType(c, _) => computeMaxStackSize(c)
      case st: StructType =>
        // Start from 0 like `check_nested_depth`, so a struct with no fields counts 1.
        1 + st.map(f => computeMaxStackSize(f.dataType)).foldLeft(0)(math.max)
      case mt: MapType =>
        2 + math.max(computeMaxStackSize(mt.keyType), computeMaxStackSize(mt.valueType))
      case _ => 1 // primitive types
    }
  }
}
