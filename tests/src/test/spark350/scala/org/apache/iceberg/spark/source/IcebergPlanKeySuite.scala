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
{"spark":["350","351","352","353","354","355","356","357","358","359"],"carryForward":"none"}
{"spark":["400"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package org.apache.iceberg.spark.source

import com.nvidia.spark.rapids.perf.PlanKey
import org.apache.iceberg.expressions.{Expression, Expressions}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.types.{IntegerType, LongType, StringType, StructField, StructType}

/** The history key of an Iceberg scan from its Iceberg filters, without a Spark session. */
class IcebergPlanKeySuite extends AnyFunSuite {

  private val read = StructType(Seq(StructField("id", LongType), StructField("p", IntegerType),
    StructField("s", StringType)))

  private def key(filters: Expression*): PlanKey =
    IcebergPlanKey.of("db.t", "uuid-t", read, filters, Nil).get

  test("the order of conjuncts and of IN values does not change the key") {
    val a = Expressions.equal("p", 1)
    val b = Expressions.greaterThan("id", 5L)
    assert(key(a, b) == key(b, a))
    assert(key(Expressions.and(a, b)) == key(Expressions.and(b, a)))
    assert(key(Expressions.in("p", 1, 2, 3)) == key(Expressions.in("p", 3, 1, 2)))
  }

  test("another value changes only the literals hash") {
    for ((x, y) <- Seq(
        Expressions.equal("p", 1) -> Expressions.equal("p", 2),
        Expressions.greaterThan("id", 5L) -> Expressions.greaterThan("id", 6L),
        Expressions.equal("s", "a") -> Expressions.equal("s", "b"),
        Expressions.in("p", 1, 2) -> Expressions.in("p", 1, 3),
        // values are hashed one by one, so a comma inside a value does not join two values
        Expressions.in("s", "a,b") -> Expressions.in("s", "a", "b"))) {
      assert(key(x).plan == key(y).plan, x)
      assert(key(x).literals != key(y).literals, x)
    }
  }

  test("another operator, column or table changes the plan hash") {
    val base = key(Expressions.equal("p", 1))
    assert(key(Expressions.notEqual("p", 1)).plan != base.plan)
    assert(key(Expressions.lessThan("p", 1)).plan != base.plan)
    assert(key(Expressions.equal("id", 1)).plan != base.plan)
    assert(key(Expressions.isNull("p")).plan != base.plan)
    assert(IcebergPlanKey.of("db.t", "uuid-u", read, Seq(Expressions.equal("p", 1)), Nil).get
      .plan != base.plan)
    // The table is identified by its UUID; a renamed table keeps its history.
    assert(IcebergPlanKey.of("db.renamed", "uuid-t", read, Seq(Expressions.equal("p", 1)), Nil)
      .get.plan == base.plan)
    assert(key().literals == PlanKey.NONE)
    assert(key(Expressions.isNull("p")).literals == PlanKey.NONE)
  }

  test("runtime filters are part of the key, their values in the literals hash") {
    val pushed = Seq(Expressions.greaterThan("id", 5L))
    val without = IcebergPlanKey.of("db.t", "uuid-t", read, pushed, Nil).get
    val one = IcebergPlanKey.of("db.t", "uuid-t", read, pushed, Seq(Expressions.in("p", 1, 2))).get
    val other = IcebergPlanKey.of("db.t", "uuid-t", read, pushed, Seq(Expressions.in("p", 3))).get
    assert(one.plan != without.plan)
    assert(one.plan == other.plan && one.literals != other.literals)
  }

  test("the key carries the table, and the literals as text for the log") {
    val k = key(Expressions.equal("p", 1), Expressions.in("s", "x", "y"))
    assert(k.source == "db.t")
    assert(k.literalsText.split(", ").toSet == Set("1", "x", "y"))
    assert(k.text.startsWith("db.t columns=id,p,s filters="))
  }
}
