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

package com.nvidia.spark.rapids.parquet

import ai.rapids.cudf.ast.AstExpression

import org.apache.spark.sql.sources._

/**
 * How a set of Spark filters was split for a hybrid scan read.
 *
 * @param ast      uncompiled AST for `pushed`, or None if nothing was pushed. The reader only
 *                 references the compiled form, so compile it where it can stay open until every
 *                 reader using it is closed.
 * @param pushed   conjuncts the reader applies exactly
 * @param residual conjuncts the reader cannot apply; Spark's filter above the scan applies them
 */
case class FilterPushdownPlan(
    ast: Option[AstExpression],
    pushed: Array[Filter],
    residual: Array[Filter])
