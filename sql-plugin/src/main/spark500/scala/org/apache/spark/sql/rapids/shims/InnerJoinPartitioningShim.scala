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
{"spark":["500"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.shims

import org.apache.spark.sql.catalyst.expressions.Expression
import org.apache.spark.sql.catalyst.plans.physical.{KeyedPartitioning, Partitioning, PartitioningCollection}

object InnerJoinPartitioningShim {
  def create(partitionings: Seq[Partitioning]): PartitioningCollection = {
    // Spark 5 records unknown-key routing in a shared KeyLayout, rather than a boolean.
    val representatives = partitionings.map(PartitioningCollection.representativeOf)
    val markers = representatives.flatten.map(_.mayContainUnknownPartitionKeys)
    val normalized = if (markers.contains(true) && markers.contains(false)) {
      val unmarkedLayout = representatives.flatten
        .find(!_.mayContainUnknownPartitionKeys).map(_.layout)
      partitionings.zip(representatives).map {
        case (p: Partitioning with Expression, Some(representative))
            if representative.mayContainUnknownPartitionKeys =>
          val copied = representative.layout.copy(unknownKeysOrigin = None)
          // Reuse the existing layout when possible, avoiding repeated collection rebuilds.
          val cleared = unmarkedLayout
            .filter(l => (l.partitionKeys eq copied.partitionKeys) && l == copied)
            .getOrElse(copied)
          p.transform {
            case k: KeyedPartitioning => k.copy(layout = cleared)
          }.asInstanceOf[Partitioning]
        case (p, _) => p
      }
    } else {
      partitionings
    }
    PartitioningCollection.fromPartitionings(normalized)
  }
}
