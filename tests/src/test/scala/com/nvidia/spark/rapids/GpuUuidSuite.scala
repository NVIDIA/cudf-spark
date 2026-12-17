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
    assert(parsed.version() == 4 && parsed.variant() == 2, s"Invalid UUID v4: $s")
  }

  test("uuid is retry-deterministic, batch-independent, and unique across queries") {
    withGpuSparkSession(spark => {
      val df = spark.range(0, 256, 1, 4).selectExpr("id", "uuid() as u")
      val first = df.collect()
      assert(df.queryExecution.executedPlan.find(_.isInstanceOf[GpuProjectExec]).isDefined)
      assert(first.length == 256 && first.sameElements(df.collect()))

      val uuids = first.map(_.getString(1)).toSet
      assert(uuids.size == 256)
      uuids.foreach(verifyValidUuidV4)

      val other = spark.range(0, 256, 1, 4).selectExpr("uuid() as u").collect().map(_.getString(0))
      assert((uuids ++ other).size == 512)

      val origBatchSize = spark.conf.getOption(RapidsConf.GPU_BATCH_SIZE_BYTES.key)
      try {
        spark.conf.set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "64")
        val smallDf = df.select(col("id"), col("u"))
        assert(first.sameElements(smallDf.collect()))
        val smallProj = smallDf.queryExecution.executedPlan.collectFirst {
          case p: GpuProjectExec => p
        }
        assert(smallProj.isDefined)
        assert(smallProj.get.metrics(GpuMetric.NUM_OUTPUT_BATCHES).value > 4L)

        spark.conf.set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "1048576")
        val largeDf = df.select(col("id"), col("u"))
        assert(first.sameElements(largeDf.collect()))
        val largeProj = largeDf.queryExecution.executedPlan.collectFirst {
          case p: GpuProjectExec => p
        }
        assert(largeProj.isDefined)
        assert(largeProj.get.metrics(GpuMetric.NUM_OUTPUT_BATCHES).value == 4L)
      } finally {
        origBatchSize match {
          case Some(v) => spark.conf.set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, v)
          case None => spark.conf.unset(RapidsConf.GPU_BATCH_SIZE_BYTES.key)
        }
      }

      val byId = first.map(r => (r.getLong(0), r.getString(1))).toMap
      assert(df.coalesce(1).collect().map(r => (r.getLong(0), r.getString(1))).toMap == byId)
      val joined = df.as("a").join(df.as("b"), col("a.u") === col("b.u"))
        .select(col("a.id"), col("b.id")).collect()
      assert(joined.length == 256 && joined.forall(r => r.getLong(0) == r.getLong(1)))
      val unioned = df.union(df).collect()
      assert(unioned.length == 512 && unioned.forall(r => byId(r.getLong(0)) == r.getString(1)))

      assert(spark.range(0, 0, 1, 2).selectExpr("id", "uuid() as u").collect().isEmpty)
      val filtered = spark.range(0, 256, 1, 4).filter("uuid() > '8'")
      val f1 = filtered.collect()
      assert(filtered.queryExecution.executedPlan.find(_.isInstanceOf[GpuFilterExec]).isDefined)
      assert(f1.nonEmpty && f1.length < 256 && f1.sameElements(filtered.collect()))
    }, new SparkConf().set(RapidsConf.METRICS_LEVEL.key, "DEBUG"))
  }

  test("uuid with explicit seed on Spark 4.0+") {
    assume(isSpark400OrLater, "uuid(seed) was added in Spark 4.0.0")
    withGpuSparkSession(spark => {
      val dfInt = spark.range(0, 128, 1, 4).selectExpr("id", "uuid(42) as u")
      val rInt = dfInt.collect()
      assert(dfInt.queryExecution.executedPlan.find(_.isInstanceOf[GpuProjectExec]).isDefined)
      assert(rInt.sameElements(
        spark.range(0, 128, 1, 4).selectExpr("id", "uuid(42L) as u").collect()))
      assert(!rInt.sameElements(
        spark.range(0, 128, 1, 4).selectExpr("id", "uuid(43) as u").collect()))
      val dfNull = spark.range(0, 64, 1, 2).selectExpr("id", "uuid(null) as u")
      val rNull = dfNull.collect()
      assert(dfNull.queryExecution.executedPlan.find(_.isInstanceOf[GpuProjectExec]).isDefined)
      assert(rNull.sameElements(dfNull.collect()))
      assert(!rNull.sameElements(
        spark.range(0, 64, 1, 2).selectExpr("id", "uuid(null) as u").collect()))
      rInt.map(_.getString(1)).foreach(verifyValidUuidV4)
    }, new SparkConf())
  }
}
