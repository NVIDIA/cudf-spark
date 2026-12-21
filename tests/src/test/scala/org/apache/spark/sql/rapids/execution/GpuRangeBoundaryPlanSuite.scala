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

package org.apache.spark.sql.rapids.execution

import java.util.Properties
import java.util.concurrent.ConcurrentLinkedQueue

import com.nvidia.spark.rapids.{GpuCoalesceExec, GpuFilterExec, GpuLocalLimitExec, GpuProjectExec,
  GpuRangeExec, RapidsConf, SparkQueryCompareTestSuite, TestUtils}

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.rdd.RDD
import org.apache.spark.scheduler.{SparkListener, SparkListenerJobStart}
import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions.{col, lit, monotonically_increasing_id, rand}
import org.apache.spark.sql.rapids.{GpuFileSourceScanExec, GpuInMemoryTableScanExec}
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.util.CallSite

class GpuRangeBoundaryPlanSuite extends SparkQueryCompareTestSuite {
  private val conf = new SparkConf()
    .set("spark.sql.adaptive.enabled", "false")
    .set("spark.sql.shuffle.partitions", "4")
    .set("spark.sql.sources.useV1SourceList", "parquet")

  private def rangeExchange(df: DataFrame): GpuShuffleExchangeExecBase = {
    df.queryExecution.executedPlan.collectFirst {
      case exchange: GpuShuffleExchangeExecBase => exchange
    }.getOrElse(fail(s"GPU range exchange not found in:\n${df.queryExecution.executedPlan}"))
  }

  private def writeInput(path: String): Unit = {
    withCpuSparkSession({ spark =>
      spark.range(100)
        .select(
          col("id").as("key"),
          (col("id") % 3).as("filter_col"),
          lit("payload").as("payload"))
        .repartition(4)
        .write
        .parquet(path)
    }, conf)
  }

  private def assertAscendingRangePartitioning(df: DataFrame): Unit = {
    val bounds = df.queryExecution.toRdd.mapPartitionsWithIndex { case (index, rows) =>
      val keys = rows.map(_.getLong(0)).toArray
      if (keys.isEmpty) Iterator.empty else Iterator.single((index, keys.min, keys.max))
    }.collect().sortBy(_._1)

    bounds.sliding(2).foreach {
      case Array((leftIndex, _, leftMax), (rightIndex, rightMin, _)) =>
        assert(leftMax <= rightMin,
          s"range partition $leftIndex has maximum key $leftMax greater than " +
            s"minimum key $rightMin in partition $rightIndex")
      case _ =>
    }
  }

  private def rangeInput(spark: org.apache.spark.sql.SparkSession, path: String): DataFrame = {
    spark.read.parquet(path)
      .filter(col("filter_col") > 0)
      .repartitionByRange(4, col("key"))
  }

  test("range boundary collection reads only keys and filter dependencies") {
    withTempPath { path =>
      writeInput(path.getCanonicalPath)

      withGpuSparkSession({ spark =>
        val result = rangeInput(spark, path.getCanonicalPath)
        val exchange = rangeExchange(result)
        val boundary = exchange.subqueries.collectFirst {
          case plan: GpuRangeBoundaryExec => plan
        }.getOrElse(fail(s"GPU range boundary plan not found in:\n$exchange"))

        assert(boundary.output.map(_.name) === Seq("key"))
        val scan = boundary.collectFirst {
          case fileScan: GpuFileSourceScanExec => fileScan
        }.getOrElse(fail(s"GPU file scan not found in:\n$boundary"))
        assert(scan.requiredSchema.fieldNames.toSeq === Seq("key", "filter_col"))
        assert(!scan.requiredSchema.fieldNames.contains("payload"))

        val rows = result.collect().sortBy(_.getLong(0))
        assert(rows.length === 66)
        assert(rows.forall(_.getString(2) == "payload"))
        assertAscendingRangePartitioning(result)
      }, conf)
    }
  }

  test("range boundary collection retains computed key dependencies") {
    withTempPath { path =>
      writeInput(path.getCanonicalPath)

      withGpuSparkSession({ spark =>
        val result = spark.read.parquet(path.getCanonicalPath)
          .select(
            (col("key") * 2 + col("filter_col")).as("range_key"),
            col("key"),
            col("payload"))
          .repartitionByRange(4, col("range_key"))
        val exchange = rangeExchange(result)
        val boundary = exchange.subqueries.collectFirst {
          case plan: GpuRangeBoundaryExec => plan
        }.getOrElse(fail(s"GPU range boundary plan not found in:\n$exchange"))

        assert(boundary.output.map(_.name) === Seq("range_key"))
        val project = boundary.collectFirst {
          case gpuProject: GpuProjectExec => gpuProject
        }.getOrElse(fail(s"GPU project not found in:\n$boundary"))
        assert(project.output.map(_.name) === Seq("range_key"))
        val scan = boundary.collectFirst {
          case fileScan: GpuFileSourceScanExec => fileScan
        }.getOrElse(fail(s"GPU file scan not found in:\n$boundary"))
        assert(scan.requiredSchema.fieldNames.toSeq === Seq("key", "filter_col"))
        assert(!scan.requiredSchema.fieldNames.contains("payload"))

        val rows = result.collect()
        assert(rows.length === 100)
        assert(rows.forall { row =>
          row.getLong(0) == row.getLong(1) * 2 + row.getLong(1) % 3 &&
            row.getString(2) == "payload"
        })
        assertAscendingRangePartitioning(result)
      }, conf)
    }
  }

  test("range boundary collection reads a partition-column-only key") {
    withTempPath { path =>
      withCpuSparkSession({ spark =>
        spark.range(100)
          .select(
            (col("id") % 5).as("partition_key"),
            col("id").as("row_id"),
            lit("payload").as("payload"))
          .write
          .partitionBy("partition_key")
          .parquet(path.getCanonicalPath)
      }, conf)

      withGpuSparkSession({ spark =>
        val result = spark.read
          .schema("row_id LONG, payload STRING, partition_key LONG")
          .parquet(path.getCanonicalPath)
          .select(col("partition_key"), col("row_id"), col("payload"))
          .repartitionByRange(4, col("partition_key"))
        val exchange = rangeExchange(result)
        val boundary = exchange.subqueries.collectFirst {
          case plan: GpuRangeBoundaryExec => plan
        }.getOrElse(fail(s"GPU range boundary plan not found in:\n$exchange"))

        assert(boundary.output.map(_.name) === Seq("partition_key"))
        val scan = boundary.collectFirst {
          case fileScan: GpuFileSourceScanExec => fileScan
        }.getOrElse(fail(s"GPU file scan not found in:\n$boundary"))
        assert(scan.requiredSchema.isEmpty)
        assert(scan.readPartitionSchema.fieldNames.toSeq === Seq("partition_key"))
        assert(scan.requiredPartitionSchema.map(_.fieldNames.toSeq) ===
          Some(Seq("partition_key")))

        val rows = result.collect()
        assert(rows.length === 100)
        assert(rows.map(_.getLong(1)).toSet === (0L until 100L).toSet)
        assert(rows.forall(_.getString(2) == "payload"))
        assertAscendingRangePartitioning(result)
      }, conf)
    }
  }

  test("key-only boundary collection can be disabled") {
    withTempPath { path =>
      writeInput(path.getCanonicalPath)

      val fallbackConf = conf.clone()
        .set(RapidsConf.RANGE_PARTITIONING_SAMPLE_KEYS_ONLY.key, "false")
      withGpuSparkSession({ spark =>
        val result = rangeInput(spark, path.getCanonicalPath)
        val exchange = rangeExchange(result)

        assert(!exchange.subqueries.exists(_.isInstanceOf[GpuRangeBoundaryExec]))
        assertAscendingRangePartitioning(result)
        val rows = result.collect()
        assert(rows.length === 66)
        assert(rows.forall(_.getString(2) == "payload"))
      }, fallbackConf)
    }
  }

  test("unsupported boundary input plan uses the original GPU input") {
    withGpuSparkSession({ spark =>
      val result = spark.range(100)
        .select(col("id").as("key"), lit("payload").as("payload"))
        .repartitionByRange(4, col("key"))
      val exchange = rangeExchange(result)

      // GpuRangeExec is not in the boundary-plan pruning allowlist, so constructing the
      // auxiliary plan must fail closed and retain the exchange's original GPU input.
      assert(!exchange.subqueries.exists(_.isInstanceOf[GpuRangeBoundaryExec]))
      assertAscendingRangePartitioning(result)
      val rows = result.collect()
      assert(rows.length === 100)
      assert(rows.forall(_.getString(1) == "payload"))
    }, conf)
  }

  test("GpuExec shares the outer call site across operators and restores the caller") {
    withGpuSparkSession({ spark =>
      val plan = spark.range(10).selectExpr("id + 1").queryExecution.executedPlan
      val rdd = plan.collectFirst { case p: GpuProjectExec => p.executeColumnar() }.get
      val ancestors = rdd.getNarrowAncestors
      assert(ancestors.nonEmpty && ancestors.forall(_.creationSite == rdd.creationSite))
      assert(spark.sparkContext.getLocalProperty(CallSite.SHORT_FORM) == null)
      assert(spark.sparkContext.getLocalProperty(CallSite.LONG_FORM) == null)
    }, conf)
  }

  private def checkJobCallSites(result: DataFrame): Unit = {
    // Require a nested job in addition to collect.
    checkJobCallSites(result.sparkSession.sparkContext, 2) {
      assert(result.collect().map(_.getLong(0)).sorted.toSeq == (1L to 100L))
    }
  }

  private def checkJobCallSites(sc: SparkContext, minJobs: Int)(run: => Unit): Unit = {
    val jobs = new ConcurrentLinkedQueue[Properties]()
    val listener = new SparkListener {
      override def onJobStart(event: SparkListenerJobStart): Unit = jobs.add(event.properties)
    }
    val caller = "RDD construction test"
    val prevShort = sc.getLocalProperty(CallSite.SHORT_FORM)
    val prevLong = sc.getLocalProperty(CallSite.LONG_FORM)
    val timeoutMs = 10000L
    TrampolineUtil.waitForListenerEvents(sc, timeoutMs)
    sc.addSparkListener(listener)
    try {
      // Supply only the short form. A leaked cache would also supply a stack trace.
      sc.setCallSite(caller)
      sc.setLocalProperty(CallSite.LONG_FORM, null)
      run
      TrampolineUtil.waitForListenerEvents(sc, timeoutMs)
      assert(jobs.size() >= minJobs)
      jobs.forEach { props =>
        assert(props.getProperty(CallSite.SHORT_FORM) == caller)
        assert(props.getProperty(CallSite.LONG_FORM) == null)
      }
    } finally {
      sc.removeSparkListener(listener)
      sc.setLocalProperty(CallSite.SHORT_FORM, prevShort)
      sc.setLocalProperty(CallSite.LONG_FORM, prevLong)
    }
  }

  test("RDD construction preserves job properties for an unprepared child subquery") {
    withGpuSparkSession({ spark =>
      val df = spark.sql("SELECT id + (SELECT max(id) FROM range(7)) FROM range(0, 20, 1, 2)")
        .coalesce(1)
      val plan = df.queryExecution.executedPlan.collectFirst { case c: GpuCoalesceExec => c }.get
      // Skip the outer executeQuery: the child's executeColumnar must start the subquery.
      checkJobCallSites(spark.sparkContext, 1) { plan.doExecuteColumnar() }
    }, conf)
  }

  test("RDD construction preserves job properties for custom GPU operators") {
    withGpuSparkSession({ spark =>
      val range = spark.range(4).queryExecution.executedPlan.collectFirst {
        case r: GpuRangeExec => r
      }.get
      val custom = new GpuCoalesceExec(1, range) {
        override protected def internalDoExecuteColumnar(): RDD[ColumnarBatch] = {
          sparkContext.parallelize(Seq(1), 1).count()
          super.internalDoExecuteColumnar()
        }
      }
      checkJobCallSites(spark.sparkContext, 1) { GpuLocalLimitExec(1, custom).executeColumnar() }
    }, conf)
  }

  test("range sampling jobs do not inherit a temporary RDD call site") {
    withGpuSparkSession({ spark =>
      val result = spark.range(0L, 100L, 1L, 2).repartitionByRange(4, col("id"))
        .selectExpr("id + 1 AS key")
      rangeExchange(result)
      checkJobCallSites(result)
    }, conf)
  }

  test("cold cache sampling and parallel file listing preserve the caller's job properties") {
    withTempPath { path =>
      val scanConf = conf.clone()
        .set("spark.sql.cache.serializer", "com.nvidia.spark.ParquetCachedBatchSerializer")
        .set("spark.sql.catalogImplementation", "in-memory")
        .set("spark.sql.warehouse.dir", path.getCanonicalPath)
        .set("spark.sql.hive.filesourcePartitionFileCacheSize", "0")
        .set("spark.sql.sources.parallelPartitionDiscovery.threshold", "1")
      TestUtils.clearCachedBatchSerializer()
      try {
        TestUtils.withGpuSparkSession(scanConf) { spark =>
          val cached = spark.range(0L, 100L, 1L, 2).repartitionByRange(4, col("id")).cache()
          try {
            val cold = cached.selectExpr("id + 1 AS key")
            withClue("cold cache: ") { checkJobCallSites(cold) }
            val plan = cold.queryExecution.executedPlan
            assert(plan.exists(_.isInstanceOf[GpuInMemoryTableScanExec]))
          } finally {
            cached.unpersist(blocking = true)
          }

          spark.range(100).selectExpr("id", "id % 4 AS part")
            .write.partitionBy("part").format("parquet").saveAsTable("call_site_test")
          val files = spark.table("call_site_test").selectExpr("id + 1 AS key")
          withClue("parallel listing: ") { checkJobCallSites(files) }
          assert(files.queryExecution.executedPlan.exists(_.isInstanceOf[GpuFileSourceScanExec]))
        }
      } finally {
        TestUtils.clearCachedBatchSerializer()
      }
    }
  }

  test("seeded random range keys preserve values and range ordering with a narrow scan") {
    withTempPath { path =>
      writeInput(path.getCanonicalPath)
      withGpuSparkSession({ spark =>
        val input = spark.read.parquet(path.getCanonicalPath)
          .select(rand(7).as("range_key"), col("key"), col("payload"))
        val expected = input.collect().sortBy(_.getLong(1))
        val result = input.repartitionByRange(4, col("range_key"))
        val boundary = rangeExchange(result).subqueries.collectFirst {
          case plan: GpuRangeBoundaryExec => plan
        }.getOrElse(fail("Expected a narrow random-key boundary plan"))
        val scan = boundary.collectFirst { case fileScan: GpuFileSourceScanExec => fileScan }.get
        assert(scan.requiredSchema.isEmpty)
        assert(result.collect().sortBy(_.getLong(1)).toSeq === expected.toSeq)
        val bounds = result.queryExecution.toRdd.mapPartitionsWithIndex { case (index, rows) =>
          val keys = rows.map(_.getDouble(0)).toArray
          if (keys.isEmpty) Iterator.empty else Iterator.single((index, keys.min, keys.max))
        }.collect().sortBy(_._1)
        bounds.sliding(2).foreach {
          case Array((_, _, leftMax), (_, rightMin, _)) => assert(leftMax <= rightMin)
          case _ =>
        }
      }, conf)
    }
  }

  test("random tie keys retain only deterministic key and filter dependencies") {
    withTempPath { path =>
      writeInput(path.getCanonicalPath)
      withGpuSparkSession({ spark =>
        val input = spark.read.parquet(path.getCanonicalPath)
          .filter(col("filter_col") > 0)
          .select((col("key") % 3).as("range_key"),
            ((rand(7) * 255) - 128).cast("byte").as("tie_key"),
            col("key"), col("payload"))
        val expected = input.collect().sortBy(_.getLong(2))
        val result = input.repartitionByRange(4, col("range_key"), col("tie_key").desc)
        val boundary = rangeExchange(result).subqueries.collectFirst {
          case plan: GpuRangeBoundaryExec => plan
        }.getOrElse(fail("Expected a narrow random tie-key boundary plan"))
        val scan = boundary.collectFirst { case fileScan: GpuFileSourceScanExec => fileScan }.get
        assert(scan.requiredSchema.fieldNames.toSeq === Seq("key", "filter_col"))
        assert(result.collect().sortBy(_.getLong(2)).toSeq === expected.toSeq)
        val bounds = result.queryExecution.toRdd.mapPartitionsWithIndex { case (index, rows) =>
          val keys = rows.map(row => (row.getLong(0), -row.getByte(1).toInt)).toArray.sorted
          if (keys.isEmpty) Iterator.empty else Iterator.single((index, keys.head, keys.last))
        }.collect().sortBy(_._1)
        val ordering = implicitly[Ordering[(Long, Int)]]
        bounds.sliding(2).foreach {
          case Array((_, _, leftMax), (_, rightMin, _)) =>
            assert(ordering.lteq(leftMax, rightMin))
          case _ =>
        }
      }, conf)
    }
  }

  test("random filter dependencies through aliases use the original GPU input") {
    withTempPath { path =>
      writeInput(path.getCanonicalPath)
      // Keep the filter above the alias projection so this exercises propagation of
      // deterministic filter dependencies through a separate project.
      val aliasConf = conf.clone().set("spark.sql.optimizer.excludedRules",
        "org.apache.spark.sql.catalyst.optimizer.PushDownPredicates," +
          "org.apache.spark.sql.catalyst.optimizer.PushPredicateThroughNonJoin")
      withGpuSparkSession({ spark =>
        val result = spark.read.parquet(path.getCanonicalPath)
          .withColumn("random_value", rand(7))
          .withColumn("filter_alias", col("random_value") * 2)
          .filter(col("filter_alias") > 1)
          .repartitionByRange(4, col("key"))
        val exchange = rangeExchange(result)
        val filter = exchange.child.collectFirst {
          case gpuFilter: GpuFilterExec
              if gpuFilter.condition.references.exists(_.name == "filter_alias") => gpuFilter
        }.getOrElse(fail(s"Expected a filter referencing filter_alias below:\n$exchange"))
        val aliasProject = filter.child.collectFirst {
          case project: GpuProjectExec
              if project.projectList.exists(_.name == "filter_alias") => project
        }.getOrElse(fail(s"Expected a separate alias projection below:\n$filter"))
        assert(aliasProject.child.exists {
          case project: GpuProjectExec =>
            project.projectList.exists(expr => expr.name == "random_value" && !expr.deterministic)
          case _ => false
        }, s"Expected the random projection below the alias projection:\n$aliasProject")
        assert(!exchange.subqueries.exists(_.isInstanceOf[GpuRangeBoundaryExec]))
        assert(result.collect().forall(_.getDouble(3) > 0.5))
      }, aliasConf)
    }
  }

  test("batch-dependent nondeterministic range keys use the original GPU input") {
    withTempPath { path =>
      writeInput(path.getCanonicalPath)
      withGpuSparkSession({ spark =>
        val result = spark.read.parquet(path.getCanonicalPath)
          .select(monotonically_increasing_id().as("range_key"), col("payload"))
          .repartitionByRange(4, col("range_key"))
        assert(!rangeExchange(result).subqueries.exists(_.isInstanceOf[GpuRangeBoundaryExec]))
        assert(result.collect().length === 100)
        assertAscendingRangePartitioning(result)
      }, conf)
    }
  }
}
