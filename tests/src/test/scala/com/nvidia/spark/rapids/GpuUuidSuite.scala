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

import com.nvidia.spark.rapids.Arm.withResource

import org.apache.spark.SparkConf
import org.apache.spark.sql.catalyst.expressions.Uuid
import org.apache.spark.sql.functions.{col, count, expr}
import org.apache.spark.sql.rapids.execution.python.GroupingIterator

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

  test("uuid inside GpuGenerateExec is stable across coalesce and union") {
    assume(cmpSparkVersion(3, 5, 0) >= 0,
      "Spark < 3.5 disallows nondeterministic expressions in Generate")
    withGpuSparkSession(spark => {
      val lazyGen = spark.range(0, 64, 1, 4).selectExpr("id", "explode(array(uuid())) as u")
      val lazyBase = lazyGen.collect()
      val lazyExec = lazyGen.queryExecution.executedPlan.collectFirst {
        case g: GpuGenerateExec => g
      }
      assert(lazyExec.isDefined && lazyExec.get.generator.fixedLenLazyExpressions.nonEmpty)
      val lazyById = lazyBase.map(r => (r.getLong(0), r.getString(1))).toMap
      assert(lazyById.size == 64 && lazyById.values.toSet.size == 64)
      assert(lazyGen.coalesce(1).collect()
        .map(r => (r.getLong(0), r.getString(1))).toMap == lazyById)
      val lazyUnioned = lazyGen.union(lazyGen).collect()
      assert(lazyUnioned.length == 128 &&
        lazyUnioned.forall(r => lazyById(r.getLong(0)) == r.getString(1)))

      val mapGen = spark.range(0, 64, 1, 4).selectExpr("id", "explode(map(uuid(), id)) as (u, v)")
      val mapBase = mapGen.collect()
      val mapExec = mapGen.queryExecution.executedPlan.collectFirst {
        case g: GpuGenerateExec => g
      }
      assert(mapExec.isDefined && mapExec.get.generator.fixedLenLazyExpressions.isEmpty)
      val mapById = mapBase.map(r => (r.getLong(0), r.getString(1))).toMap
      assert(mapById.size == 64 && mapById.values.toSet.size == 64)
      assert(mapGen.coalesce(1).collect()
        .map(r => (r.getLong(0), r.getString(1))).toMap == mapById)
      val mapUnioned = mapGen.union(mapGen).collect()
      assert(mapUnioned.length == 128 &&
        mapUnioned.forall(r => mapById(r.getLong(0)) == r.getString(1)))
    }, new SparkConf())
  }

  test("uuid inside GpuExpandExec is stable across coalesce and union") {
    assume(cmpSparkVersion(3, 5, 0) >= 0,
      "Spark < 3.5 disallows nondeterministic expressions in Generate")
    withGpuSparkSession(spark => {
      val expandDf = spark.range(0, 64, 1, 4).selectExpr("id", "stack(2, uuid(), uuid()) as u")
      val expandBase = expandDf.collect()
      assert(expandDf.queryExecution.executedPlan.find(_.isInstanceOf[GpuExpandExec]).isDefined)
      val expandById = expandBase.groupBy(_.getLong(0)).map {
        case (k, rows) => k -> rows.map(_.getString(1)).toSet
      }
      assert(expandById.size == 64 && expandById.values.forall(_.size == 2))
      assert(expandDf.coalesce(1).collect().groupBy(_.getLong(0)).map {
        case (k, rows) => k -> rows.map(_.getString(1)).toSet
      } == expandById)
      val expandUnioned = expandDf.union(expandDf).collect()
      assert(expandUnioned.length == 256 && expandUnioned.groupBy(_.getLong(0)).forall {
        case (k, rows) => rows.length == 4 && rows.map(_.getString(1)).toSet == expandById(k)
      })

      val expandPreprojDf = spark.range(0, 64, 1, 4).selectExpr(
        "id",
        "stack(2, concat(uuid(), cast(id + 1 as string)), " +
          "concat(uuid(), cast(id + 1 as string))) as u")
      val expandPreprojBase = expandPreprojDf.collect()
      val expandPreprojExec = expandPreprojDf.queryExecution.executedPlan.collectFirst {
        case e: GpuExpandExec => e
      }
      assert(expandPreprojExec.isDefined)
      assert(expandPreprojExec.get.projections.exists(
        _.exists(_.exists(_.isInstanceOf[GpuUuid]))))
      assert(expandPreprojExec.get.metrics("preprojectTime").value > 0L)
      val expandPreprojById = expandPreprojBase.groupBy(_.getLong(0)).map {
        case (k, rows) => k -> rows.map(_.getString(1)).toSet
      }
      assert(expandPreprojById.size == 64 && expandPreprojById.values.forall(_.size == 2))
      assert(expandPreprojDf.coalesce(1).collect().groupBy(_.getLong(0)).map {
        case (k, rows) => k -> rows.map(_.getString(1)).toSet
      } == expandPreprojById)
      val expandPreprojUnioned = expandPreprojDf.union(expandPreprojDf).collect()
      assert(expandPreprojUnioned.length == 256 &&
        expandPreprojUnioned.groupBy(_.getLong(0)).forall {
          case (k, rows) => rows.length == 4 &&
            rows.map(_.getString(1)).toSet == expandPreprojById(k)
        })
    }, new SparkConf().set(RapidsConf.METRICS_LEVEL.key, "DEBUG"))
  }

  test("uuid inside GpuHashAggregateExec is stable across coalesce and union") {
    withGpuSparkSession(spark => {
      val aggDf = spark.range(0, 64, 1, 4)
        .groupBy("id")
        .agg(count("*").as("cnt"), expr("uuid()").as("u"))
      val aggBase = aggDf.collect()
      val aggExec = aggDf.queryExecution.executedPlan.collectFirst {
        case a: GpuHashAggregateExec => a
      }
      assert(aggExec.isDefined && aggExec.get.outputPartitioning.numPartitions > 1)
      assert(aggExec.get.resultExpressions.exists(_.exists(_.isInstanceOf[GpuUuid])))
      val baseIds = aggBase.map(_.getLong(0)).toSet
      val baseUuids = aggBase.map(_.getString(2)).toSet
      assert(baseIds.size == 64 && baseUuids.size == 64)
      val coalesced = aggDf.coalesce(1).collect()
      assert(coalesced.map(_.getLong(0)).toSet == baseIds)
      assert(coalesced.map(_.getString(2)).toSet == baseUuids)
      val aggUnioned = aggDf.union(aggDf).collect()
      assert(aggUnioned.length == 128)
      assert(aggUnioned.map(_.getLong(0)).toSet == baseIds)
      val unionUuidCounts = aggUnioned.groupBy(_.getString(2)).map {
        case (u, rows) => u -> rows.length
      }
      assert(unionUuidCounts.keySet == baseUuids && unionUuidCounts.values.forall(_ == 2))
    }, new SparkConf().set("spark.sql.shuffle.partitions", "4"))
  }

  test("GpuUuidMeta falls back to CPU when randomSeed is empty and converts resolved seed") {
    val confChecked = new RapidsConf(Map(
      RapidsConf.TEST_RETRY_CONTEXT_CHECK_ENABLED.key -> "true"))
    val unresolvedMeta = GpuOverrides.wrapExpr(Uuid(None), confChecked, None)
    unresolvedMeta.tagForGpu()
    assert(!unresolvedMeta.canThisBeReplaced)
    assert(unresolvedMeta.explain(all = true).contains(
      "Uuid expression does not have a resolved random seed"))

    val resolvedChecked = GpuOverrides.wrapExpr(Uuid(Some(42L)), confChecked, None)
    resolvedChecked.tagForGpu()
    assert(resolvedChecked.canThisBeReplaced)
    assert(resolvedChecked.convertToGpu() == GpuUuid(42L, doContextCheck = true))

    val confUnchecked = new RapidsConf(Map(
      RapidsConf.TEST_RETRY_CONTEXT_CHECK_ENABLED.key -> "false"))
    val resolvedUnchecked = GpuOverrides.wrapExpr(Uuid(Some(42L)), confUnchecked, None)
    resolvedUnchecked.tagForGpu()
    assert(resolvedUnchecked.canThisBeReplaced)
    assert(resolvedUnchecked.convertToGpu() == GpuUuid(42L, doContextCheck = false))
  }

  test("uuid mixed with non-retryable expressions works with retryContextCheck enabled") {
    withGpuSparkSession(spark => {
      val projDf = spark.range(0, 16, 1, 2)
        .selectExpr("id",
          "concat(uuid(), '-', cast(monotonically_increasing_id() as string)) as u")
      val projRows = projDf.collect()
      assert(projDf.queryExecution.executedPlan.find(_.isInstanceOf[GpuProjectExec]).isDefined)
      assert(projRows.length == 16)
      projRows.foreach(r => verifyValidUuidV4(r.getString(1).substring(0, 36)))

      val filterDf = spark.range(0, 64, 1, 2)
        .filter("uuid() > '0' AND monotonically_increasing_id() >= 0")
      val filterRows = filterDf.collect()
      assert(filterDf.queryExecution.executedPlan.find(_.isInstanceOf[GpuFilterExec]).isDefined)
      assert(filterRows.nonEmpty)
    }, new SparkConf().set(RapidsConf.TEST_RETRY_CONTEXT_CHECK_ENABLED.key, "true"))
  }

  test("GroupingIterator evaluates retryable partitionSpec with retryContextCheck enabled") {
    withGpuSparkSession(spark => {
      val rangePlan = spark.range(0, 8, 1, 1).queryExecution.executedPlan.collectFirst {
        case r: GpuRangeExec => r
      }.get
      val partUuid = GpuUuid(42L, doContextCheck = true)
      val groupedRows = rangePlan.executeColumnar().mapPartitionsWithIndex { (partIndex, iter) =>
        GpuNondeterministic.initializeAll(Seq(partUuid), partIndex)
        val groupingIter = new GroupingIterator(iter, Seq(partUuid), NoopMetric, NoopMetric)
        groupingIter.map { cb =>
          withResource(cb)(_.numRows())
        }
      }.collect()
      assert(groupedRows.length == 8 && groupedRows.sum == 8)
    }, new SparkConf())
  }
}
