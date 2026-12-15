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

/**
 * What the plugin frees when a SQL query ends, as spark.cudf.memory.reclaimOnQueryEnd names it.
 * Each part runs on its own, where its own checks admit it.
 *
 * @param parts the parts that the key names
 */
case class QueryEndReclaimPolicy(parts: Set[QueryEndReclaimPolicy.Part.Value])

object QueryEndReclaimPolicy {
  /** A part of the policy, by its name in the key. */
  object Part extends Enumeration {
    val Shuffle: Value = Value("shuffle")
    val Broadcast: Value = Value("broadcast")
  }

  /** The part names that the key accepts. */
  val acceptedNames: Set[String] = Set(Part.Shuffle.toString, Part.Broadcast.toString)

  /** The policy that a list of accepted part names asks for. */
  def fromNames(names: Seq[String]): QueryEndReclaimPolicy =
    QueryEndReclaimPolicy(names.map(Part.withName).toSet)
}
