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

import java.util.UUID

import org.apache.spark.SparkConf
import org.apache.spark.sql.functions.col

class GpuUuidSuite extends SparkQueryCompareTestSuite {

  private def verifyValidUuidV4(s: String): Unit = {
    val parsed = UUID.fromString(s)
    assert(parsed.version() == 4, s"Expected UUID v4, got ${parsed.version()} for $s")
    assert(parsed.variant() == 2, s"Expected UUID variant 2, got ${parsed.variant()} for $s")
  }

  test("uuid produces identical results on repeated collect of same DataFrame") {
    withGpuSparkSession(spark => {
      val df = spark.range(0, 1024, 1, 4).selectExpr("id", "uuid() as u")
      val first = df.collect()
      val second = df.collect()
      assert(df.queryExecution.executedPlan.find(_.isInstanceOf[GpuProjectExec]).isDefined)
      assert(first.length == 1024)
      assert(first.sameElements(second))
      val unique = first.map(_.getString(1)).toSet
      assert(unique.size == 1024)
      unique.foreach(verifyValidUuidV4)
    }, new SparkConf())
  }

  test("independent uuid queries produce distinct UUIDs") {
    withGpuSparkSession(spark => {
      val df1 = spark.range(0, 256, 1, 4).selectExpr("uuid() as u")
      val df2 = spark.range(0, 256, 1, 4).selectExpr("uuid() as u")
      val u1 = df1.collect().map(_.getString(0))
      val u2 = df2.collect().map(_.getString(0))
      val combined = (u1 ++ u2).toSet
      assert(combined.size == 512)
      combined.foreach(verifyValidUuidV4)
    }, new SparkConf())
  }

  test("uuid is stable across different batch sizes for the same DataFrame") {
    withGpuSparkSession(spark => {
      val df = spark.range(0, 1000, 1, 4).selectExpr("id", "uuid() as u")
      spark.conf.set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "64")
      val smallBatches = df.collect()
      spark.conf.set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "1048576")
      val largeBatches = df.collect()
      assert(smallBatches.length == 1000)
      assert(smallBatches.sameElements(largeBatches))
    }, new SparkConf())
  }

  test("uuid is stable across self-join and coalesce and union") {
    withGpuSparkSession(spark => {
      val df = spark.range(0, 256, 1, 4).selectExpr("id", "uuid() as u")
      val baseline = df.collect().map(r => (r.getLong(0), r.getString(1))).toMap

      val coalesced = df.coalesce(1).collect().map(r => (r.getLong(0), r.getString(1))).toMap
      assert(coalesced == baseline)

      val joined = df.as("a")
        .join(df.as("b"), col("a.u") === col("b.u"))
        .select(col("a.id"), col("b.id"))
        .collect()
      assert(joined.length == 256)
      joined.foreach(r => assert(r.getLong(0) == r.getLong(1)))

      val unioned = df.union(df).collect().map(r => (r.getLong(0), r.getString(1)))
      assert(unioned.length == 512)
      unioned.foreach { case (id, u) =>
        assert(baseline(id) == u)
      }
    }, new SparkConf())
  }

  test("uuid works on empty DataFrame and in filter") {
    withGpuSparkSession(spark => {
      val emptyDf = spark.range(0, 0, 1, 2).selectExpr("id", "uuid() as u")
      assert(emptyDf.collect().isEmpty)

      val filteredDf = spark.range(0, 512, 1, 4).filter("uuid() > '8'")
      val first = filteredDf.collect()
      val second = filteredDf.collect()
      assert(filteredDf.queryExecution.executedPlan.find(_.isInstanceOf[GpuFilterExec]).isDefined)
      assert(first.sameElements(second))
      assert(first.nonEmpty && first.length < 512)
    }, new SparkConf())
  }

  test("uuid with explicit seed on Spark 4.0+") {
    assume(isSpark400OrLater, "uuid(seed) was added in Spark 4.0.0")
    withGpuSparkSession(spark => {
      val df1 = spark.range(0, 256, 1, 4).selectExpr("id", "uuid(42) as u")
      val df2 = spark.range(0, 256, 1, 4).selectExpr("id", "uuid(42L) as u")
      val df3 = spark.range(0, 256, 1, 4).selectExpr("id", "uuid(43) as u")
      val dfNull = spark.range(0, 64, 1, 2).selectExpr("id", "uuid(null) as u")

      val r1 = df1.collect()
      val r2 = df2.collect()
      val r3 = df3.collect()
      val rNull1 = dfNull.collect()
      val rNull2 = dfNull.collect()

      assert(df1.queryExecution.executedPlan.find(_.isInstanceOf[GpuProjectExec]).isDefined)
      assert(r1.sameElements(r2))
      assert(!r1.sameElements(r3))
      assert(rNull1.sameElements(rNull2))
      r1.map(_.getString(1)).foreach(verifyValidUuidV4)
    }, new SparkConf())
  }
}
