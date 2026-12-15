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
{"spark":["430"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.shims

import org.apache.spark.sql.catalyst.expressions.Expression
import org.apache.spark.sql.catalyst.plans.physical.{KeyedPartitioning, Partitioning, PartitioningCollection}

object InnerJoinPartitioningShim {
  def create(partitionings: Seq[Partitioning]): PartitioningCollection = {
    // SPARK-59050: inner equality removes undeclared keys when marked and unmarked
    // keyed inputs meet. Match Spark's ShuffledJoin before enforcing collection invariants.
    val markers = partitionings.flatMap(PartitioningCollection.keyedMarkerOf)
    val normalized = if (markers.contains(true) && markers.contains(false)) {
      partitionings.map {
        case p: Partitioning with Expression
            if PartitioningCollection.keyedMarkerOf(p).contains(true) =>
          p.transform {
            case k: KeyedPartitioning if k.mayContainUnknownPartitionKeys =>
              k.copy(mayContainUnknownPartitionKeys = false)
          }.asInstanceOf[Partitioning]
        case p => p
      }
    } else {
      partitionings
    }
    PartitioningCollection.fromPartitionings(normalized)
  }
}
