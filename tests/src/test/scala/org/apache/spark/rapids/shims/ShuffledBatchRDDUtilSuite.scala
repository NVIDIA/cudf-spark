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

package org.apache.spark.rapids.shims

import java.lang.reflect.{InvocationHandler, Method, Proxy}

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.execution.ShufflePartitionSpec
import org.apache.spark.sql.rapids.execution.ShuffledBatchRDDPartition

class ShuffledBatchRDDUtilSuite extends AnyFunSuite {
  test("reject unrecognized ShufflePartitionSpec subtypes") {
    val label = "OrderedMapOutputsPartitionSpec(4, 2)"
    val handler = new InvocationHandler {
      override def invoke(proxy: Any, method: Method, args: Array[AnyRef]): AnyRef =
        if (method.getName == "toString") label else null
    }
    val spec = Proxy.newProxyInstance(
      classOf[ShufflePartitionSpec].getClassLoader,
      Array(classOf[ShufflePartitionSpec]),
      handler).asInstanceOf[ShufflePartitionSpec]
    val part = ShuffledBatchRDDPartition(0, spec)

    val locErr = intercept[UnsupportedOperationException] {
      ShuffledBatchRDDUtil.preferredLocations(part, dependency = null)
    }
    assert(locErr.getMessage == s"Unsupported shuffle partition spec: $label")

    val readerErr = intercept[UnsupportedOperationException] {
      ShuffledBatchRDDUtil.getReaderAndPartSize(
        part, context = null, dependency = null, sqlMetricsReporter = null)
    }
    assert(readerErr.getMessage == s"Unsupported shuffle partition spec: $label")
  }
}
