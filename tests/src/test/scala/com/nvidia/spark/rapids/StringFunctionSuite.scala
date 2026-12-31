/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION.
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

import org.apache.hadoop.fs.Path
import org.apache.parquet.example.data.simple.SimpleGroupFactory
import org.apache.parquet.hadoop.example.ExampleParquetWriter
import org.apache.parquet.schema.MessageTypeParser
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.sql.Row
import org.apache.spark.sql.catalyst.optimizer.BuildRight
import org.apache.spark.sql.execution.{RangeExec, RowToColumnarExec, SparkPlan}
import org.apache.spark.sql.execution.adaptive.{AdaptiveSparkPlanExec, QueryStageExec}
import org.apache.spark.sql.execution.exchange.ShuffleExchangeExec
import org.apache.spark.sql.execution.joins.{BroadcastHashJoinExec, SortMergeJoinExec}
import org.apache.spark.sql.functions.{col, lower, upper}
import org.apache.spark.sql.rapids.{ExecutionPlanCaptureCallback, GpuRegExpUtils}
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims._

 /*
 * Different versions of Java support different versions of Unicode.
 *
 * java 8  :  unicode 6.2
 * java 9  :  unicode 8.0     (unsupported)
 * java 10 :  unicode 8.0     (unsupported)
 * java 11 :  unicode 10.0
 * java 12 :  unicode 11.0    (unsupported)
 * java 13 :  unicode 12.1
 * java 17 :  unicode 13.0    (unsupported)
 *
 */
object SupportedUnicodeVersion extends Enumeration {
  val UNICODE_6 = 0
  val UNICODE_10 = 1
  val UNICODE_12 = 2
  val UNICODE_13 = 3

  val NUM_UNICODE_VERSIONS = 4
  val UNICODE_UNSUPPORTED = 5

  val currentSupportedVersion = UNICODE_12
}

/*
 * Cudf only supports a single version of Unicode (currently, 12.1). However, people running
 * various versions of Java that support different unicode versions will see different results
 * from Spark cpu. The lists below represent characters which we know will come up 'incorrect'
 * during a test, depending on Java/unicode version. To work around this, we maintain lists of
 * known bad characters for earlier versions of Java/unicode so that the tests don't break.
 */
object CudfIncompatibleCodepoints {
  val uppercaseIncompatible = Array[List[Int]](
                                  // Java 8 / unicode 6.2
                                  List( 604,   609,   618,   620,   642,   647,   669,   670,
                                        1011,  4304,  4305,  4306,  4307,  4308,  4309,  4310,
                                        4311,  4312,  4313,  4314,  4315,  4316,  4317,  4318,
                                        4319,  4320,  4321,  4322,  4323,  4324,  4325,  4326,
                                        4327,  4328,  4329,  4330,  4331,  4332,  4333,  4334,
                                        4335,  4336,  4337,  4338,  4339,  4340,  4341,  4342,
                                        4343,  4344,  4345,  4346,  4349,  4350,  4351,  7566),

                                  // java 11, unicode 10
                                  List( 642,   4304,  4305,  4306,  4307,  4308,  4309,  4310,
                                        4311,  4312,  4313,  4314,  4315,  4316,  4317,  4318,
                                        4319,  4320,  4321,  4322,  4323,  4324,  4325,  4326,
                                        4327,  4328,  4329,  4330,  4331,  4332,  4333,  4334,
                                        4335,  4336,  4337,  4338,  4339,  4340,  4341,  4342,
                                        4343,  4344,  4345,  4346,  4349,  4350,  4351,  7566,
                                        42900),

                                  // java 13, unicode 12
                                  List(),

                                  // java 17, unicode 13
                                  List(411, 612, 42952, 42954, 42998))

  val lowercaseIncompatible = Array[List[Int]](
                                  // Java 8 / unicode 6.2
                                  List( 5024,  5025,  5026,  5027,  5028,  5029,  5030,  5031,
                                        5032,  5033,  5034,  5035,  5036,  5037,  5038,  5039,
                                        5040,  5041,  5042,  5043,  5044,  5045,  5046,  5047,
                                        5048,  5049,  5050,  5051,  5052,  5053,  5054,  5055,
                                        5056,  5057,  5058,  5059,  5060,  5061,  5062,  5063,
                                        5064,  5065,  5066,  5067,  5068,  5069,  5070,  5071,
                                        5072,  5073,  5074,  5075,  5076,  5077,  5078,  5079,
                                        5080,  5081,  5082,  5083,  5084,  5085,  5086,  5087,
                                        5088,  5089,  5090,  5091,  5092,  5093,  5094,  5095,
                                        5096,  5097,  5098,  5099,  5100,  5101,  5102,  5103,
                                        5104,  5105,  5106,  5107,  5108),

                                  // java 11, unicode 10
                                  List(),

                                  // java 13, unicode 12
                                  List(),

                                  // java 17, unicode 13
                                  List(42951, 42953, 42997))
}

/*
 * Different versions of Java support different versions of Unicode.  this class provides
 * the valid list of codepoints for whatever version of Java is being run.  It also
 * provides filtered lists of codepoints that are known to be broken in cudf.
 *
 * java 8  :  unicode 6.2
 * java 9  :  unicode 8.0     (unsupported)
 * java 10 :  unicode 8.0     (unsupported)
 * java 11 :  unicode 10.0
 * java 12 :  unicode 11.0    (unsupported)
 * java 13 :  unicode 12.1
 * java 17 :  unicode 13.0    (unsupported)
 *
 */
object TestCodepoints {
  val validCodepoints = (0 until 65536).filter(Character.isDefined).map(i => (i, i.toChar.toString))
  val validCodepointIndices = validCodepoints.map(tuple => tuple._1)

  // determine what 'supported' version of unicode we're using, if any
  def getActiveUnicodeVersion(): Int = {
    val vp = System.getProperties().getProperty("java.specification.version").split('.')

    // java <= 8
    if (vp(0).toInt == 1 && vp.length > 1) {
      if(vp(1).toInt == 8){
        return SupportedUnicodeVersion.UNICODE_6
      }
      return SupportedUnicodeVersion.UNICODE_UNSUPPORTED
    }

    // java 9+
    vp(0).toInt match {
      case 11 => SupportedUnicodeVersion.UNICODE_10
      case 13 => SupportedUnicodeVersion.UNICODE_12
      case 17 => SupportedUnicodeVersion.UNICODE_13
      case _ => SupportedUnicodeVersion.UNICODE_UNSUPPORTED
    }
  }
  // print out a warning if we're on an unsupported version
  if (getActiveUnicodeVersion() == SupportedUnicodeVersion.UNICODE_UNSUPPORTED) {
    val javaVersion = System.getProperty("java.specification.version")
    ConsoleOutput.writeLine(s"WARNING : Unsupported version of Java ($javaVersion). " +
      "You may encounter unexpected test failures")
  }

  // get the unicode index to use. if we are on an unknown/unsupported version, just
  // default to unicode 12
  def getUnicodeIncompatibleIndex(): Int = {
    val version = getActiveUnicodeVersion()
    if (version == SupportedUnicodeVersion.UNICODE_UNSUPPORTED) {
      SupportedUnicodeVersion.UNICODE_12
    } else {
      version
    }
  }

  // all unicode codepoints valid for this particular version of Java/Unicode.
  def validCodepointCharsDF(session: SparkSession): DataFrame = {
    import session.implicits._
    validCodepoints.toDF("indices", "strings")
  }

  // codepoint chars that we know should be working.  known issues in cudf are filtered out here
  def uppercaseCompatibleCharsDF(session: SparkSession): DataFrame = {
    import session.implicits._
    val version = getUnicodeIncompatibleIndex()
    val utf8Chars = (validCodepointIndices diff
      CudfIncompatibleCodepoints.uppercaseIncompatible(version)).map(i => i.toChar.toString)
    utf8Chars.toDF("strings")
  }

  // codepoint chars that we know should be working.  known issues in cudf are filtered out here
  def lowercaseCompatibleCharsDF(session: SparkSession): DataFrame = {
    import session.implicits._
    val version = getUnicodeIncompatibleIndex()
    val utf8Chars = (validCodepointIndices diff
      CudfIncompatibleCodepoints.lowercaseIncompatible(version)).map(i => i.toChar.toString)
    utf8Chars.toDF("strings")
  }
}

class StringOperatorsSuite extends SparkQueryCompareTestSuite {
  test("coalesce skips substring_index with a dynamic minimum count") {
    val conf = minCountFilterConf
    def query(spark: SparkSession): DataFrame = spark.sql(
      """SELECT coalesce(if(id < 2, 'ok', null),
        |  substring_index('a', 'a', if(id = 0, 1, -2147483648))) AS out
        |FROM range(0, 2, 1, 1)""".stripMargin)
    val expected = withCpuSparkSession(spark => query(spark).collect().toSeq, conf)
    assert(expected == Seq(Row("ok"), Row("ok")))
    withGpuSparkSession(spark => {
      val df = query(spark)
      assert(df.collect().toSeq == expected)
      assertRowPlan(df.queryExecution.executedPlan)
    }, conf)
  }

  test("a GPU input filter preserves substring_index short-circuiting and early termination") {
    def query(spark: SparkSession): DataFrame = {
      // COALESCE skips the minimum count on id=1, and LIMIT stops before id=3.
      spark.range(0, 4, 1, 1).where("id > 0").selectExpr(
        "coalesce(if(id = 1, 'ok', null), " +
          "substring_index('a_b', '_', if(id = 2, 1, -2147483648))) AS out").limit(2)
    }
    Seq(true, false).foreach { gpuFilter =>
      val conf = minCountFilterConf
        .set("spark.sql.adaptive.enabled", "false")
        .set("spark.cudf.sql.exec.FilterExec", gpuFilter.toString)
        .set("spark.cudf.sql.exec.CollectLimitExec", "true")
        .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
          "CollectLimitExec,ProjectExec,FilterExec,RangeExec")
      val expected = withCpuSparkSession(spark => query(spark).collect().toSeq, conf)
      assert(expected == Seq(Row("ok"), Row("a")))
      withGpuSparkSession(spark => {
        val df = query(spark)
        assert(df.collect().toSeq == expected)
        val plan = df.queryExecution.executedPlan
        if (gpuFilter) {
          ExecutionPlanCaptureCallback.assertContains(plan, "GpuFilterExec")
          ExecutionPlanCaptureCallback.assertContains(plan, "GpuRangeExec")
          ExecutionPlanCaptureCallback.assertContains(plan, "ProjectExec")
          ExecutionPlanCaptureCallback.assertContains(plan, "CollectLimitExec")
          ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuProjectExec")
          ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuCpuBridgeExpression")
        } else {
          assertRowPlan(plan)
        }
      }, conf)
    }
  }

  test("a small collect limit stops a large range before generating a GPU batch") {
    val conf = minCountFilterConf.set("spark.sql.adaptive.enabled", "false")
      .set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "1g")
      .set(RapidsConf.TEST_ALLOWED_NONGPU.key, "CollectLimitExec,ProjectExec,FilterExec,RangeExec")
    def query(spark: SparkSession): DataFrame =
      spark.range(0, 10000000, 1, 1).where("id > 0")
        .selectExpr("substring_index('a_b', '_', if(id <= 2, 1, -2147483648))").limit(2)

    val expected = withCpuSparkSession(spark => query(spark).collect().toList, conf)
    assert(expected == List(Row("a"), Row("a")))
    withGpuSparkSession(spark => {
      val df = query(spark)
      assert(df.collect().toList == expected)
      val plan = df.queryExecution.executedPlan
      assertRowPlan(plan)
      val range = TestUtils.findOperator(plan, _.isInstanceOf[RangeExec]).get
      assert(range.metrics("numOutputRows").value == 3L)
    }, conf)
  }

  test("a batch filter cannot evaluate an ANSI cast beyond the requested rows") {
    val conf = minCountFilterConf
      .set("spark.sql.adaptive.enabled", "false")
      .set("spark.sql.ansi.enabled", "true")
      .set(RapidsConf.TEST_ALLOWED_NONGPU.key, "CollectLimitExec,ProjectExec,FilterExec,RangeExec")
    def query(spark: SparkSession): DataFrame = {
      spark.range(0, 2, 1, 1)
        .where("cast(if(id = 0, '1', 'bad') as int) > 0")
        .selectExpr("substring_index('a_b', '_', if(id = 0, 1, -2147483648))")
        .limit(1)
    }
    val expected = withCpuSparkSession(spark => query(spark).collect().toSeq, conf)
    assert(expected == Seq(Row("a")))
    withGpuSparkSession(spark => {
      val df = query(spark)
      assert(df.collect().toSeq == expected)
      assertRowPlan(df.queryExecution.executedPlan)
    }, conf)
  }

  test("Parquet filtering keeps dynamic substring_index group keys on rows across AQE stages") {
    withTempPath { dir =>
      val path = dir.getCanonicalPath
      withCpuSparkSession { spark =>
        spark.range(0, 5, 1, 2).selectExpr("id",
          "date_add(date '2020-01-01', cast(id as int)) AS day",
          "if(id <= 1, -2147483648, if(id = 2, 2, 1)) AS cnt").write.parquet(path)
      }
      val regex = "cast(id as string) rlike '^[1-9][0-9]*$'"
      def query(spark: SparkSession, predicate: String): DataFrame = {
        // Spark decodes the DATE even when the filter runs on GPU. It removes id=0
        // and COALESCE skips the remaining minimum count on id=1.
        spark.read.parquet(path).where(predicate).selectExpr(
          "coalesce(if(day = date '2020-01-02', 'ok', null), " +
            "substring_index('a_b_c', '_', cnt)) AS k")
          .groupBy("k").count()
      }
      val modes = Seq(("PERFILE", false, regex), ("PERFILE", true, regex),
        ("AUTO", false, regex), ("AUTO", true, regex), ("COALESCING", true, regex),
        ("MULTITHREADED", true, regex), ("AUTO", true, "id > 0"),
        ("AUTO", true, "not (cast(id as string) rlike '^0')"))
      modes.foreach { case (reader, adaptive, predicate) =>
        val conf = minCountFilterConf
          .set("spark.sql.sources.useV1SourceList", "parquet")
          .set("spark.sql.files.maxPartitionBytes", "4m")
          .set("spark.sql.adaptive.enabled", adaptive.toString)
          .set("spark.sql.shuffle.partitions", "2")
          .set(RapidsConf.PARQUET_READER_TYPE.key, reader)
          .set(RapidsConf.PARQUET_HYBRID_SCAN_ENABLED.key, "false")
          .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
            "FileSourceScanExec,ColumnarToRowExec,FilterExec,ProjectExec," +
              "HashAggregateExec,ShuffleExchangeExec,AQEShuffleReadExec,SortExec")
        val expected = withCpuSparkSession(
          spark => query(spark, predicate).collect().toList.sortBy(_.getString(0)), conf)
        assert(expected == List(Row("a", 2L), Row("a_b", 1L), Row("ok", 1L)))
        withGpuSparkSession(spark => {
          val df = query(spark, predicate)
          assert(df.collect().toList.sortBy(_.getString(0)) == expected)
          val plan = df.queryExecution.executedPlan
          if (adaptive) {
            // Spark 3.3 keeps isFinalPlan private. AdaptiveQueryExecSuite uses the same
            // plan header to check the final state on versions without a public getter.
            assert(ExecutionPlanCaptureCallback.containsFinalAdaptivePlan(plan) ||
              plan.toString.startsWith("AdaptiveSparkPlan isFinalPlan=true"), plan)
            val executed = plan.asInstanceOf[AdaptiveSparkPlanExec].executedPlan
            assert(TestUtils.findOperator(executed, _.isInstanceOf[QueryStageExec]).nonEmpty)
          }
          if (predicate != regex) {
            // Avoid a GPU round trip for a comparison or a rewritten prefix test.
            assertRowPlan(plan)
          } else {
            val exchange = TestUtils.findOperator(plan, _.isInstanceOf[ShuffleExchangeExec])
              .getOrElse(fail(s"Expected a CPU shuffle:\n$plan"))
            ExecutionPlanCaptureCallback.assertContains(exchange, "GpuFilterExec")
            ExecutionPlanCaptureCallback.assertContains(exchange, "ProjectExec")
            ExecutionPlanCaptureCallback.assertContains(exchange, "HashAggregateExec")
            ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuCpuBridgeExpression")
            ExecutionPlanCaptureCallback.assertContains(exchange, "FileSourceScanExec")
            ExecutionPlanCaptureCallback.assertNotContain(exchange, "GpuFileSourceScanExec")
            assert(spark.conf.get(RapidsConf.PARQUET_READER_TYPE.key) == reader)
            if (adaptive && reader == "AUTO") {
              // ORDER BY adds a range exchange over an attribute. It must not
              // force the regex filter in an earlier stage back to the CPU.
              val ordered = query(spark, predicate).orderBy("k")
              assert(ordered.collect().toList == expected)
              val orderedPlan = ordered.queryExecution.executedPlan
              ExecutionPlanCaptureCallback.assertContains(orderedPlan, "SortExec")
              ExecutionPlanCaptureCallback.assertContains(orderedPlan, "GpuFilterExec")
              ExecutionPlanCaptureCallback.assertNotContain(orderedPlan, "GpuCpuBridgeExpression")
            }
          }
        }, conf)
      }
    }
  }

  test("a GPU filter preserves Spark decoding of physical Parquet dates as integers") {
    withTempPath { dir =>
      val path = dir.getCanonicalPath
      // Spark reads a DATE requested as INT as raw epoch days, without a rebase check.
      val schema = MessageTypeParser.parseMessageType(
        "message rows { required int32 d (DATE); required int32 cnt; }")
      Arm.withResource(ExampleParquetWriter.builder(new Path(path)).withType(schema)
          .withDictionaryEncoding(false).build()) { writer =>
        val groups = new SimpleGroupFactory(schema)
        Seq("1500-01-01", "2020-01-01").foreach { date =>
          writer.write(groups.newGroup().append("d", java.time.LocalDate.parse(date)
            .toEpochDay.toInt).append("cnt", 1))
        }
      }
      val conf = minCountFilterConf
        .set("spark.sql.sources.useV1SourceList", "parquet")
        .set("spark.sql.adaptive.enabled", "false")
        .set("spark.sql.shuffle.partitions", "2")
        .set(RapidsConf.PARQUET_READER_TYPE.key, "PERFILE")
        .set(RapidsConf.PARQUET_HYBRID_SCAN_ENABLED.key, "false")
        .set("spark.sql.parquet.datetimeRebaseModeInRead", "EXCEPTION")
        .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
          "ProjectExec,FileSourceScanExec,ColumnarToRowExec,HashAggregateExec," +
            "ShuffleExchangeExec,AQEShuffleReadExec")
      def query(spark: SparkSession): DataFrame = {
        spark.read.schema("d INT, cnt INT").parquet(path)
          .where("regexp_extract(cast(cnt as string), '([0-9]+)', 1) = '1'")
          .selectExpr("substring_index(concat(cast(d as string), '_x'), '_', cnt) AS k")
          .groupBy("k").count()
      }
      val expected = withCpuSparkSession(spark => query(spark).collect().toSet, conf)
      assert(expected == Set(Row("-171664", 1L), Row("18262", 1L)))
      withGpuSparkSession(spark => {
        val df = query(spark)
        assert(df.collect().toSet == expected)
        val plan = df.queryExecution.executedPlan
        ExecutionPlanCaptureCallback.assertContains(plan, "GpuFilterExec")
        ExecutionPlanCaptureCallback.assertContains(plan, "FileSourceScanExec")
        ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuFileSourceScanExec")
        ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuCpuBridgeExpression")
      }, conf)

      // Preserve Spark decoding even when neither count can overflow.
      val bridgeConf = conf.clone().set(RapidsConf.ENABLE_CPU_BRIDGE.key, "true")
        .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
          "FileSourceScanExec,ColumnarToRowExec,ProjectExec")
      def project(spark: SparkSession): DataFrame = spark.read.schema("d INT, cnt INT")
        .parquet(path).selectExpr("d", "substring_index('a_b','_',if(d < 0, 1, 2)) AS k")
      val projected = withCpuSparkSession(spark => project(spark).collect().toSet, bridgeConf)
      assert(projected == Set(Row(-171664, "a"), Row(18262, "a_b")))
      withGpuSparkSession(spark => {
        val df = project(spark)
        assert(df.collect().toSet == projected)
        val plan = df.queryExecution.executedPlan
        ExecutionPlanCaptureCallback.assertContains(plan, "FileSourceScanExec")
        ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuFileSourceScanExec")
        assertRowPlan(plan)
      }, bridgeConf)
    }
  }

  test("an untagged columnar wrapper preserves mandatory CPU execution") {
    withGpuSparkSession(spark => {
      val child = RangeExec(org.apache.spark.sql.catalyst.plans.logical.Range(
        0L, 3L, 1L, Some(1)))
      RapidsMeta.requireCpuPlan(child, "test mandatory row execution")
      val wrapper = RowToColumnarExec(child)
      assert(wrapper.getTagValue(RapidsMeta.requiredCpuPlanTag).isEmpty)
      assertRowPlan(new GpuTransitionOverrides(spark).apply(wrapper))
    }, minCountFilterConf.set(RapidsConf.TEST_ALLOWED_NONGPU.key,
      "RowToColumnarExec,RangeExec"))
  }

  private def aqeJoinConf: SparkConf = minCountFilterConf
    .set("spark.sql.adaptive.enabled", "true")
    .set("spark.sql.autoBroadcastJoinThreshold", "-1")
    .set("spark.sql.adaptive.autoBroadcastJoinThreshold", "10485760")
    .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
      "ProjectExec,FilterExec,RangeExec,ShuffleExchangeExec,SortExec,SortMergeJoinExec," +
        "BroadcastHashJoinExec,BroadcastExchangeExec,AQEShuffleReadExec")

  test("AQE join rewrites preserve mandatory CPU execution across query stages") {
    val conf = aqeJoinConf
    def joined(spark: SparkSession): DataFrame = {
      def side = spark.range(0, 4, 1, 1).where(
        "id < 3 AND substring_index(if(id < 3, null, 'a'), 'a', -2147483648) IS NULL")
        .repartition(2)
      val left = side
      val right = side.selectExpr("id AS rid")
      left.join(right, left("id") === right("rid"))
    }
    val expected = withCpuSparkSession(spark => joined(spark).collect().toSet, conf)
    assert(expected == Set(Row(0L, 0L), Row(1L, 1L), Row(2L, 2L)))
    withGpuSparkSession(spark => {
      val df = joined(spark)
      val adaptive = df.queryExecution.executedPlan.asInstanceOf[AdaptiveSparkPlanExec]
      assert(TestUtils.findOperator(adaptive,
        _.isInstanceOf[SortMergeJoinExec]).nonEmpty)
      assert(df.collect().toSet == expected)
      val finalPlan = adaptive.executedPlan
      assert(TestUtils.findOperator(finalPlan,
        _.isInstanceOf[BroadcastHashJoinExec]).nonEmpty, finalPlan)
      assert(TestUtils.findOperator(finalPlan, _.isInstanceOf[QueryStageExec]).nonEmpty)
      assertRowPlan(finalPlan)
      assert(!GpuOverrides.probablyGpuPlan(adaptive, new RapidsConf(adaptive.conf)))
    }, conf)
  }

  test("AQE preserves row execution when the broadcast build side reuses a shuffle") {
    val conf = aqeJoinConf
      .set("spark.sql.exchange.reuse", "true")
      .set("spark.sql.shuffle.partitions", "2")
    def joined(spark: SparkSession): DataFrame = {
      val df = spark.range(0, 4, 1, 2)
        .where("substring_index('a_b', '_', cast(id as int)) = 'a'")
      df.join(df, Seq("id"), "left")
    }
    val expected = withCpuSparkSession(spark => joined(spark).collect().toSeq, conf)
    assert(expected == Seq(Row(1L)))
    withGpuSparkSession(spark => {
      val df = joined(spark)
      assert(df.collect().toSeq == expected)
      val plan = df.queryExecution.executedPlan
      val join = TestUtils.findOperator(plan, _.isInstanceOf[BroadcastHashJoinExec])
        .getOrElse(fail(s"Expected a broadcast hash join:\n$plan"))
        .asInstanceOf[BroadcastHashJoinExec]
      assert(join.buildSide == BuildRight)
      ExecutionPlanCaptureCallback.assertContains(join.right, "ReusedExchangeExec")
      assertRowPlan(plan)
    }, conf)
  }

  private val minCountOnThirdRow = "substring_index(if(id < 2, null, 'a'), 'a', -2147483648)"

  private def assertRowPlan(plan: SparkPlan): Unit = {
    assert(TestUtils.findOperator(plan, _.isInstanceOf[GpuExec]).isEmpty,
      s"Expected Spark row execution, got:\n$plan")
  }

  private def minCountFilter(spark: SparkSession) =
    spark.range(0, 3, 1, 1).where(s"$minCountOnThirdRow is null")

  private def minCountFilterConf: SparkConf = new SparkConf()
    .set(RapidsConf.ALLOW_DISABLE_ENTIRE_PLAN.key, "false")
    .set(RapidsConf.TEST_ALLOWED_NONGPU.key, "ProjectExec,FilterExec,RangeExec")

  test("isEmpty stops before evaluating a later substring_index minimum count") {
    val conf = minCountFilterConf
    if (isSpark400OrLater) {
      // Spark 4 adds a physical collect limit for this action.
      conf.set(RapidsConf.TEST_ALLOWED_NONGPU.key,
        "CollectLimitExec,ProjectExec,FilterExec,RangeExec")
    }
    val fromCpu = withCpuSparkSession(spark => minCountFilter(spark).isEmpty, conf)
    assert(!fromCpu)
    TrampolineUtil.cleanupAnyExistingSession()
    withGpuSparkSession(spark => {
      ExecutionPlanCaptureCallback.startCapture()
      var plans = Array.empty[SparkPlan]
      try {
        assert(minCountFilter(spark).isEmpty == fromCpu)
      } finally {
        plans = ExecutionPlanCaptureCallback.getResultsWithTimeout()
      }
      assert(plans.length == 1, s"Expected one isEmpty plan, got ${plans.toSeq}")
      ExecutionPlanCaptureCallback.assertContains(plans.head, "FilterExec")
      assertRowPlan(plans.head)
    }, conf)
  }

  test("a mandatory CPU plan still rejects a required GPU operator in test mode") {
    val conf = minCountFilterConf
      .set(RapidsConf.TEST_VALIDATE_EXECS_ONGPU.key, "GpuProjectExec")
    withGpuSparkSession(spark => {
      val child = RangeExec(org.apache.spark.sql.catalyst.plans.logical.Range(
        0L, 3L, 1L, Some(1)))
      RapidsMeta.requireCpuPlan(child, "test mandatory row execution")
      val error = intercept[IllegalArgumentException] {
        new GpuTransitionOverrides(spark).apply(child)
      }
      assert(error.getMessage.contains("does not contain the following execs: GpuProjectExec"))
    }, conf)
  }

  test("AQE GPU prediction respects a mandatory CPU plan") {
    val conf = minCountFilterConf.set("spark.sql.adaptive.enabled", "true")
    withGpuSparkSession(spark => {
      // The filter reads from a global limit over another stage.
      val df = spark.range(0, 4, 1, 2).limit(3).where(s"$minCountOnThirdRow is null")
        .repartition(2).selectExpr("id + 1 as v")
      val adaptive = df.queryExecution.executedPlan.asInstanceOf[AdaptiveSparkPlanExec]
      assert(!GpuOverrides.probablyGpuPlan(adaptive, new RapidsConf(adaptive.conf)))
    }, conf)
  }

  test("GPU execution resumes after a CPU shuffle above a row-sensitive filter") {
    Seq(false, true).foreach { adaptive =>
      val conf = minCountFilterConf.set("spark.sql.adaptive.enabled", adaptive.toString)
        .set("spark.sql.ansi.enabled", "false")
        .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
          "FilterExec,RangeExec,ShuffleExchangeExec,AQEShuffleReadExec")
      def query(spark: SparkSession): DataFrame =
        minCountFilter(spark).repartition(2).selectExpr("id + 1 as v")

      // Before SPARK-58443, negating Int.MinValue overflows when Spark reaches row 3.
      // On fixed runtimes that row is filtered out. Reject every other error or result.
      def collectRows(df: DataFrame): Option[List[Long]] = {
        try {
          Some(df.collect().map(_.getLong(0)).sorted.toList)
        } catch {
          case e: Exception if Iterator.iterate[Throwable](e)(_.getCause).takeWhile(_ != null)
              .exists(_.isInstanceOf[NegativeArraySizeException]) => None
        }
      }
      def valid(spark: SparkSession): DataFrame = spark.range(0, 2, 1, 1)
        .where(s"$minCountOnThirdRow is null").repartition(2).selectExpr("id + 1 as v")
      val expected = withCpuSparkSession(spark => {
        val result = collectRows(query(spark))
        assert(result.orElse(collectRows(valid(spark))).contains(List(1L, 2L)))
        result
      }, conf)
      withGpuSparkSession(spark => {
        val full = query(spark)
        assert(collectRows(full) == expected)
        // A failed query has no completed adaptive plan. Check the same shuffle with
        // just the two valid rows on those runtimes.
        val df = if (expected.isDefined) full else valid(spark)
        if (expected.isEmpty) {
          assert(collectRows(df).contains(List(1L, 2L)))
        }
        val plan = df.queryExecution.executedPlan
        if (adaptive) {
          val aqe = plan.asInstanceOf[AdaptiveSparkPlanExec]
          assert(GpuOverrides.probablyGpuPlan(aqe, new RapidsConf(aqe.conf)), aqe)
        }
        ExecutionPlanCaptureCallback.assertContains(plan, "GpuProjectExec")
        val exchange = TestUtils.findOperator(plan, _.isInstanceOf[ShuffleExchangeExec])
          .getOrElse(fail(s"Expected a CPU shuffle:\n$plan"))
        ExecutionPlanCaptureCallback.assertContains(exchange, "FilterExec")
        assertRowPlan(exchange)
      }, conf)
    }
  }

  test("collect limit stays on rows directly above a pinned repartition") {
    val conf = minCountFilterConf.set("spark.sql.adaptive.enabled", "false")
      .set("spark.cudf.sql.exec.CollectLimitExec", "true")
      .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
        "CollectLimitExec,FilterExec,RangeExec,ShuffleExchangeExec")
    def query(spark: SparkSession) = spark.range(0, 2, 1, 1)
      .where(s"$minCountOnThirdRow is null").repartition(2).limit(1)

    val expected = withCpuSparkSession(spark => query(spark).collect().toList, conf)
    withGpuSparkSession(spark => {
      val df = query(spark)
      assert(df.collect().toList == expected)
      val plan = df.queryExecution.executedPlan
      ExecutionPlanCaptureCallback.assertContains(plan, "CollectLimitExec")
      ExecutionPlanCaptureCallback.assertContains(plan, "ShuffleExchangeExec")
      assertRowPlan(plan)
    }, conf)
  }

  test("a global limit stops on rows before the remaining projection runs on GPU") {
    Seq(false, true).foreach { adaptive =>
      val conf = minCountFilterConf.set("spark.sql.adaptive.enabled", adaptive.toString)
        .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
          "GlobalLimitExec,LocalLimitExec,ProjectExec,RangeExec,ShuffleExchangeExec," +
            "AQEShuffleReadExec")
      // Only the first row of each input partition has a valid count.
      def query(spark: SparkSession): DataFrame = spark.range(0, 6, 1, 2)
        .selectExpr("substring_index('a_b', '_', if(id % 3 = 0, 1, -2147483648)) as k")
        .limit(1).where("k = 'a'").selectExpr("concat(k, k) as v")
      val expected = withCpuSparkSession(spark => query(spark).collect().toList, conf)
      assert(expected == List(Row("aa")))
      withGpuSparkSession(spark => {
        val df = query(spark)
        assert(df.collect().toList == expected)
        val plan = df.queryExecution.executedPlan
        ExecutionPlanCaptureCallback.assertContains(plan, "GpuProjectExec")
        ExecutionPlanCaptureCallback.assertContains(plan, "GlobalLimitExec")
        ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuGlobalLimitExec")
        val exchange = TestUtils.findOperator(plan, _.isInstanceOf[ShuffleExchangeExec])
          .getOrElse(fail(s"Expected a CPU shuffle:\n$plan"))
        ExecutionPlanCaptureCallback.assertContains(exchange, "LocalLimitExec")
        assertRowPlan(exchange)
      }, conf)
    }
  }

  test("consuming all rows after a shuffle can still skip aggregate arguments") {
    Seq(false, true).foreach { adaptive =>
      val conf = minCountFilterConf.set("spark.sql.ansi.enabled", "true")
        .set("spark.sql.adaptive.enabled", adaptive.toString)
        .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
          "ProjectExec,FilterExec,RangeExec,ShuffleExchangeExec,AQEShuffleReadExec," +
            "HashAggregateExec,SortAggregateExec")
      def query(spark: SparkSession, first: Boolean): DataFrame = {
        val input = spark.range(0, 2, 1, 1).where(s"$minCountOnThirdRow is null").repartition(1)
        if (first) {
          input.selectExpr("first(1D / (1 - id)) AS v")
        } else {
          input.selectExpr("coalesce(if(id >= 0, id, null), 1L DIV (1L - id)) AS v")
            .groupBy().sum("v")
        }
      }
      Seq(false, true).foreach { first =>
        val expected = withCpuSparkSession(spark => query(spark, first).collect().toList, conf)
        assert(expected == List(if (first) Row(1.0) else Row(1L)))
        withGpuSparkSession(spark => {
          val df = query(spark, first)
          assert(df.collect().toList == expected)
          val plan = df.queryExecution.executedPlan
          if (first) {
            assertRowPlan(plan)
          } else {
            ExecutionPlanCaptureCallback.assertContains(plan, "ProjectExec")
            ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuProjectExec")
          }
        }, conf)
      }
    }
  }

  test("a second shuffle can skip a failing branch in its partition key") {
    Seq(false, true).foreach { adaptive =>
      val conf = minCountFilterConf.set("spark.sql.ansi.enabled", "true")
        .set("spark.sql.adaptive.enabled", adaptive.toString)
        .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
          "ProjectExec,FilterExec,RangeExec,ShuffleExchangeExec,AQEShuffleReadExec")
      def query(spark: SparkSession): DataFrame = spark.range(0, 2, 1, 1)
        .where(s"$minCountOnThirdRow is null").repartition(1)
        .selectExpr("id ^ 1L as v")
        .repartition(2, org.apache.spark.sql.functions.expr(
          "coalesce(if(v >= 0L, v, null), 1L DIV v)"))
      val expected = withCpuSparkSession(spark => query(spark).collect().toSet, conf)
      assert(expected == Set(Row(0L), Row(1L)))
      withGpuSparkSession(spark => {
        val df = query(spark)
        assert(df.collect().toSet == expected)
        assertRowPlan(df.queryExecution.executedPlan)
      }, conf)
    }
  }

  test("a dynamic count can feed a GPU regex projection after repartitioning") {
    val conf = minCountFilterConf.set("spark.sql.adaptive.enabled", "true")
      .set(RapidsConf.ENABLE_REGEXP.key, "true")
      .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
        "ProjectExec,RangeExec,ShuffleExchangeExec,AQEShuffleReadExec,HashAggregateExec")
    def query(spark: SparkSession): DataFrame = spark.range(0, 4, 1, 2)
      .selectExpr("substring_index('a1-b2', '-', cast(id % 2 + 1 as int)) as k")
      .repartition(2).selectExpr("length(regexp_replace(k, '[0-9]', '')) as v")
      .groupBy().sum("v")
    val expected = withCpuSparkSession(spark => query(spark).collect().toList, conf)
    assert(expected == List(Row(8L)))
    withGpuSparkSession(spark => {
      val df = query(spark)
      assert(df.collect().toList == expected)
      val plan = df.queryExecution.executedPlan
      ExecutionPlanCaptureCallback.assertContains(plan, "GpuRegExpReplace")
      ExecutionPlanCaptureCallback.assertContains(plan, "GpuProjectExec")
      ExecutionPlanCaptureCallback.assertContains(plan, "GpuHashAggregateExec")
      ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuCpuBridgeExpression")
    }, conf)
  }

  test("a regex replacement after a shuffle skips invalid groups when no row matches") {
    Seq(false, true).foreach { adaptive =>
      val conf = minCountFilterConf.set("spark.sql.adaptive.enabled", adaptive.toString)
        .set(RapidsConf.ENABLE_REGEXP.key, "true")
        .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
          "ProjectExec,RangeExec,ShuffleExchangeExec,AQEShuffleReadExec,HashAggregateExec")
      def query(spark: SparkSession): DataFrame = spark.range(0, 4, 1, 2)
        .selectExpr("substring_index('a1-b2', '-', cast(id % 2 + 1 as int)) as k")
        .repartition(2).selectExpr("length(regexp_replace(k, '(z)', '$2')) as v")
        .groupBy().sum("v")
      val expected = withCpuSparkSession(spark => query(spark).collect().toList, conf)
      assert(expected == List(Row(14L)))
      withGpuSparkSession(spark => {
        val df = query(spark)
        assert(df.collect().toList == expected)
        ExecutionPlanCaptureCallback.assertNotContain(
          df.queryExecution.executedPlan, "GpuRegExpReplaceWithBackref")
      }, conf)
    }
  }

  test("a limit stops before a later ANSI error even after a materialized shuffle") {
    val conf = minCountFilterConf.set("spark.sql.ansi.enabled", "true")
      .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
        "CollectLimitExec,ProjectExec,FilterExec,RangeExec,ShuffleExchangeExec,AQEShuffleReadExec")
    def query(spark: SparkSession): DataFrame = spark.range(0, 2, 1, 1)
      .where(s"$minCountOnThirdRow is null").repartition(1)
      .selectExpr("1D / (1 - id) as v").limit(1)
    val expected = withCpuSparkSession(spark => query(spark).collect().toList, conf)
    assert(expected == List(Row(1.0)))
    withGpuSparkSession(spark => {
      val df = query(spark)
      assert(df.collect().toList == expected)
      val plan = df.queryExecution.executedPlan
      ExecutionPlanCaptureCallback.assertContains(plan, "ShuffleExchangeExec")
      ExecutionPlanCaptureCallback.assertContains(plan, "ProjectExec")
      ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuProjectExec")
    }, conf)
  }

  test("a shuffle followed by executeTake must not evaluate the entire projection") {
    Seq(false, true).foreach { adaptive =>
      val conf = minCountFilterConf.set("spark.sql.ansi.enabled", "true")
        .set("spark.sql.adaptive.enabled", adaptive.toString)
        .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
          "ProjectExec,FilterExec,RangeExec,ShuffleExchangeExec,AQEShuffleReadExec")
      def query(spark: SparkSession): DataFrame = spark.range(0, 2, 1, 1)
        .where(s"$minCountOnThirdRow is null").repartition(1)
        .selectExpr("1D / (1 - id) as v")
      def take(spark: SparkSession): List[Double] = {
        val plan = query(spark).queryExecution.executedPlan
        val rows = plan.executeTake(1).map(_.getDouble(0)).toList
        assertRowPlan(plan)
        assert(query(spark).queryExecution.toRdd.take(1).map(_.getDouble(0)).toList == rows)
        rows
      }
      val expected = withCpuSparkSession(take, conf)
      assert(expected == List(1.0))
      withGpuSparkSession(spark => assert(take(spark) == expected), conf)
    }
  }

  test("a safe count above a limit cannot expose an ANSI error below it") {
    val conf = minCountFilterConf.set("spark.sql.ansi.enabled", "true")
      .set(RapidsConf.ENABLE_CPU_BRIDGE.key, "true")
      .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
        "FilterExec,GlobalLimitExec,LocalLimitExec,ProjectExec,RangeExec")
    def query(spark: SparkSession): DataFrame = spark.range(0, 2, 1, 1)
      .selectExpr("1D / (1 - id) as x").limit(1).where("x > 0")
      .selectExpr("substring_index('a_b', '_', if(x = 1D, 1, 2)) as k")
    val expected = withCpuSparkSession(spark => query(spark).collect().toList, conf)
    assert(expected == List(Row("a")))
    withGpuSparkSession(spark => {
      val df = query(spark)
      assert(df.collect().toList == expected)
      assertRowPlan(df.queryExecution.executedPlan)
    }, conf)
  }

  test("a dynamic count under LIMIT does not read ahead, with or without an ANSI sibling") {
    val conf = minCountFilterConf.set("spark.sql.ansi.enabled", "true")
      .set(RapidsConf.ENABLE_CPU_BRIDGE.key, "true")
      .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
        "CollectLimitExec,ProjectExec,RangeExec")
    def query(spark: SparkSession, sibling: Boolean): DataFrame = {
      val count = "substring_index('a_b', '_', if(id = 0L, 1, 2)) as k"
      val input = spark.range(0, 2, 1, 1)
      if (sibling) input.selectExpr(count, "1D / (1 - id) as v").limit(1)
      else input.selectExpr(count).limit(1)
    }
    Seq(false, true).foreach { sibling =>
      val expected = withCpuSparkSession(spark => query(spark, sibling).collect().toList, conf)
      assert(expected == (if (sibling) List(Row("a", 1.0)) else List(Row("a"))))
      withGpuSparkSession(spark => {
        val df = query(spark, sibling)
        assert(df.collect().toList == expected)
        val plan = df.queryExecution.executedPlan
        assertRowPlan(plan)
        ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuCpuBridgeExpression")
      }, conf)
    }
  }

  test("isEmpty after a shuffle stops before an error in a later filter row") {
    val conf = minCountFilterConf.set("spark.sql.ansi.enabled", "true")
      .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
        "CollectLimitExec,ProjectExec,FilterExec,RangeExec,ShuffleExchangeExec,AQEShuffleReadExec")
    def query(spark: SparkSession): DataFrame = spark.range(0, 2, 1, 1)
      .where(s"$minCountOnThirdRow is null").repartition(1)
      .where("1D / (1 - monotonically_increasing_id()) > 0D").toDF()
    val expected = withCpuSparkSession(spark => query(spark).isEmpty, conf)
    assert(!expected)
    withGpuSparkSession(spark => assert(query(spark).isEmpty == expected), conf)
  }

  test("a safe count under a local limit preserves short-circuiting above the shuffle") {
    Seq(false, true).foreach { adaptive =>
      val conf = minCountFilterConf.set("spark.sql.ansi.enabled", "true")
        .set("spark.sql.adaptive.enabled", adaptive.toString)
        .set(RapidsConf.ENABLE_CPU_BRIDGE.key, "true")
        .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
          "CollectLimitExec,FilterExec,GlobalLimitExec,LocalLimitExec,ShuffleExchangeExec," +
            "ProjectExec,RangeExec,AQEShuffleReadExec")
      // Both partitions start with a count of 1 regardless of shuffle read order.
      // The outer limit needs only the first row. The second would divide by zero.
      def query(spark: SparkSession): DataFrame = spark.range(0, 6, 1, 2)
        .selectExpr("substring_index('a_b', '_', if(id < 4L, 1, 2)) as k").limit(2)
        .where("length(k) / (1 - monotonically_increasing_id()) > 0D").limit(1)
      val expected = withCpuSparkSession(spark => query(spark).collect().toList, conf)
      assert(expected == List(Row("a")))
      withGpuSparkSession(spark => {
        val df = query(spark)
        assert(df.collect().toList == expected)
        val plan = df.queryExecution.executedPlan
        ExecutionPlanCaptureCallback.assertContains(plan, "FilterExec")
        ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuFilterExec")
      }, conf)
    }
  }

  test("a literal minimum count keeps GPU input filtering below a row limit") {
    val conf = minCountFilterConf.set("spark.sql.adaptive.enabled", "false")
      .set(RapidsConf.TEST_ALLOWED_NONGPU.key, "CollectLimitExec,ProjectExec")
    def query(spark: SparkSession): DataFrame =
      spark.range(0, 3, 1, 1).where("id > 0").selectExpr(s"$minCountOnThirdRow as k").limit(1)
    val expected = withCpuSparkSession(spark => query(spark).collect().toList, conf)
    assert(expected == List(Row(null)))
    withGpuSparkSession(spark => {
      val df = query(spark)
      assert(df.collect().toList == expected)
      val plan = df.queryExecution.executedPlan
      Seq("GpuRangeExec", "GpuFilterExec", "ProjectExec", "CollectLimitExec").foreach { name =>
        ExecutionPlanCaptureCallback.assertContains(plan, name)
      }
      ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuCpuBridgeExpression")
    }, conf)
  }

  if (cmpSparkVersion(3, 5, 0) >= 0) {
    test("WindowGroupLimit stops before evaluating a later substring_index minimum count") {
      val conf = new SparkConf().set("spark.sql.adaptive.enabled", "false")
        .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
          "FilterExec,WindowExec,WindowGroupLimitExec,ProjectExec,RangeExec")
      def ranked(spark: SparkSession): DataFrame = spark.range(0, 3, 1, 1)
        .selectExpr("id", s"$minCountOnThirdRow as v")
        .selectExpr("*", "rank() over (order by id) as rk").where("rk <= 1")

      val fromCpu = withCpuSparkSession(spark => ranked(spark).collect().toSeq, conf)
      assert(fromCpu == Seq(Row(0L, null, 1)))
      withGpuSparkSession(spark => {
        val df = ranked(spark)
        assert(df.collect().toSeq == fromCpu)
        val plan = df.queryExecution.executedPlan
        ExecutionPlanCaptureCallback.assertContains(plan, "WindowGroupLimitExec")
        assertRowPlan(plan)
      }, conf)
    }
  }

  testGpuFallback("coalesce skips substring_index with the minimum count on non-null rows",
      "ProjectExec", nullableStringsFromCsv,
      execsAllowedNonGpu = Seq("ProjectExec", "FileSourceScanExec", "ShuffleExchangeExec",
        "Alias", "Coalesce", "SubstringIndex", "AttributeReference", "Literal")) { frame =>
    frame.selectExpr("coalesce(strings, substring_index(strings, 'a', -2147483648))")
  }

  testGpuFallback("limit above a second projection skips substring_index on later rows",
      "CollectLimitExec", spark => spark.range(0, 2, 1, 1).toDF(), repart = 0,
      conf = new SparkConf().set("spark.cudf.sql.exec.CollectLimitExec", "true"),
      execsAllowedNonGpu = Seq("CollectLimitExec", "ProjectExec", "RangeExec", "Alias",
        "SubstringIndex", "If", "EqualTo", "AttributeReference", "Literal", "Concat")) { frame =>
    // Referencing v twice keeps a second projection between substring_index and the limit.
    frame.selectExpr("substring_index(if(id = 0, null, 'a'), 'a', -2147483648) as v")
      .selectExpr("concat(v, v)").limit(1)
  }

  testGpuFallback("local limit stops before substring_index can throw under an aggregate",
      "LocalLimitExec", spark => spark.range(0, 2, 1, 1).toDF(), repart = 0,
      execsAllowedNonGpu = Seq("SortAggregateExec", "HashAggregateExec", "GlobalLimitExec",
        "LocalLimitExec", "ProjectExec", "RangeExec", "Alias", "SubstringIndex", "If", "EqualTo",
        "AttributeReference", "Literal")) { frame =>
    frame.selectExpr("substring_index(if(id = 0, null, 'a'), 'a', -2147483648) as v")
      .limit(1).selectExpr("max(v)")
  }

  testGpuFallback("the outer limit can stop before the inner limit",
      "FilterExec", spark => spark.range(0, 3, 1, 1).toDF(), repart = 0,
      execsAllowedNonGpu = Seq("CollectLimitExec", "GlobalLimitExec", "LocalLimitExec",
        "FilterExec", "GreaterThanOrEqual", "ProjectExec", "RangeExec", "Alias",
        "SubstringIndex", "If", "EqualTo", "AttributeReference", "Literal")) { frame =>
    frame.selectExpr("id", "substring_index(if(id = 0, null, 'a'), 'a', -2147483648) as v")
      .limit(2).where("id >= 0").limit(1)
  }

  if (isSpark340OrLater) {
    // Spark 3.4+ can stop after the first row of an already sorted partition.
    testGpuFallback("ordered limit skips substring_index on later rows of a sorted input",
        "TakeOrderedAndProjectExec", spark => spark.range(0, 2, 1, 1).toDF(), repart = 0,
        execsAllowedNonGpu = Seq("TakeOrderedAndProjectExec", "SortOrder", "ProjectExec",
          "RangeExec", "Alias", "SubstringIndex", "If", "EqualTo", "AttributeReference",
          "Literal")) { frame =>
      frame.selectExpr("id", "substring_index(if(id = 0, null, 'a'), 'a', -2147483648) as v")
        .orderBy("id").limit(1)
    }
  }

  testSparkResultsAreEqual("nested substring_index with the adjacent count stays on GPU",
      nullableStringsFromCsv, existClasses = "GpuSubstringIndex") { frame =>
    frame.selectExpr("coalesce(strings, substring_index(strings, 'a', -2147483647))")
  }

  test("substring_index keeps a row projection for dynamic counts over Parquet") {
    withTempPath { dir =>
      // Materialize typed columns so the optimizer cannot fold counts or inline their producers.
      val path = dir.getCanonicalPath
      withCpuSparkSession { spark =>
        spark.range(0, 2, 1, 1).selectExpr(
          "if(id = 0, 'a_b_c', 'x_y_z') AS s", "id = 0 AS flag",
          "cast(id + 1 as tinyint) AS b", "cast(-id - 1 as smallint) AS sh",
          "if(id = 0, 1, -2147483648) AS cnt", "if(id = 0, '1', 'bad') AS txt")
          .write.parquet(path)
      }
      val conf = minCountFilterConf
        .set("spark.sql.sources.useV1SourceList", "parquet")
        .set("spark.sql.ansi.enabled", "true")
        .set(RapidsConf.ENABLE_CPU_BRIDGE.key, "true")
        .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
          "FileSourceScanExec,ColumnarToRowExec,ProjectExec")
      def safe(spark: SparkSession): DataFrame = spark.read.parquet(path).selectExpr(
        "substring_index(s, '_', if(flag, 1, 2))",
        "substring_index(s, '_', case when cnt = 1 then 2 when flag then 1 end)",
        "substring_index(s, '_', cast(b as int))",
        "substring_index(s, '_', cast(sh as int))")

      val expected = withCpuSparkSession(spark => safe(spark).collect().toList, conf)
      assert(expected == List(Row("a", "a_b", "a", "c"), Row("x_y", null, "x_y", "y_z")))
      withGpuSparkSession(spark => {
        val df = safe(spark)
        assert(df.collect().toList == expected)
        val plan = df.queryExecution.executedPlan
        assertRowPlan(plan)
        ExecutionPlanCaptureCallback.assertContains(plan, "SubstringIndex")
        ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuCpuBridgeExpression")
      }, conf)

      // The second row would throw either for the minimum count or for an ANSI cast.
      val limitConf = conf.clone().set(RapidsConf.TEST_ALLOWED_NONGPU.key,
        "CollectLimitExec,ProjectExec,ColumnarToRowExec,FileSourceScanExec")
      Seq("cnt", "if(flag, 1, -2147483648)", "case when flag then 1 else -2147483648 end",
        "if(cast(txt as int) > 0, 1, 2)", "cast(cast(txt as smallint) as int)").foreach { count =>
        def limited(spark: SparkSession): DataFrame = spark.read.parquet(path)
          .selectExpr(s"substring_index(s, '_', $count)").limit(1)
        val first = withCpuSparkSession(spark => limited(spark).collect().toList, limitConf)
        assert(first == List(Row("a")), count)
        withGpuSparkSession(spark => {
          val df = limited(spark)
          assert(df.collect().toList == first, count)
          val plan = df.queryExecution.executedPlan
          ExecutionPlanCaptureCallback.assertContains(plan, "ProjectExec")
          ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuCpuBridgeExpression")
          ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuProjectExec")
        }, limitConf)
      }
    }
  }

  INCOMPAT_testSparkResultsAreEqual("Test compatible values upper case modifier",
    TestCodepoints.uppercaseCompatibleCharsDF) {
    frame => frame.select(upper(col("strings")))
  }

  INCOMPAT_testSparkResultsAreEqual("Test compatible values lower case modifier",
    TestCodepoints.lowercaseCompatibleCharsDF) {
    frame => frame.select(lower(col("strings")))
  }
}

class RegExpUtilsSuite extends AnyFunSuite {
  test("isEmptyRepetition treats inline flags as zero-width") {
    assert(GpuRegExpUtils.isEmptyRepetition("(?i)a*"))
    assert(!GpuRegExpUtils.isEmptyRepetition("(?i)a+"))
  }

  test("countGroups ignores non-capturing groups") {
    val cases = Seq(
      "(?:(a))" -> 1,
      "(?:(a)(b))" -> 2,
      "(?:(a)|(b))" -> 2,
      "(x)(?:(a)|(b))(y)" -> 4)

    cases.foreach { case (pattern, expected) =>
      assert(GpuRegExpUtils.countGroups(pattern) == expected)
    }
  }

  test("get list of choices from regexp for multi-replace") {
    val regexChoices = Map(
      "aa|bb" -> Seq("aa", "bb"),
      "(aa)|(bb)" -> Seq("aa", "bb"),
      "aa|bb|cc" -> Seq("aa", "bb", "cc"),
      "(aa)|(bb)|(cc)" -> Seq("aa", "bb", "cc"),
      "aa|bb|cc|dd" -> Seq("aa", "bb", "cc", "dd"),
      "(aa|bb)|(cc|dd)" -> Seq("aa", "bb", "cc", "dd"),
      "aa|bb|cc|dd|ee" -> Seq("aa", "bb", "cc", "dd", "ee"),
      "aa|bb|cc|dd|ee|ff" -> Seq("aa", "bb", "cc", "dd", "ee", "ff"),
      "foo(cat)" -> Seq("foocat"),
      "(foo)(cat)" -> Seq("foocat"),
      "(foo)(cat)|(bar)(dog)" -> Seq("foocat", "bardog"),
      "a\n|b\t|c\r" -> Seq("a\n", "b\t", "c\r")
    )

    regexChoices.foreach { case (pattern, choices) =>
      val (ast, _) = (new CudfRegexTranspiler(RegexReplaceMode)).getTranspiledAST(pattern,
              None, Some(""))
      val result = GpuRegExpUtils.getChoicesFromRegex(ast)
      assert(result.isDefined && result.forall(_ == choices))
    }

    Seq("foo(cat|dog)", "(cat|dog)foo").foreach { pattern =>
      val (ast, _) = (new CudfRegexTranspiler(RegexReplaceMode)).getTranspiledAST(pattern,
        None, Some(""))
      assert(GpuRegExpUtils.getChoicesFromRegex(ast).isEmpty,
        s"mixed sequence must not use stringReplaceMulti: $pattern")
    }

    val emptySequence = RegexSequence(
      scala.collection.mutable.ListBuffer.empty[RegexAST])
    assert(GpuRegExpUtils.getChoicesFromRegex(emptySequence).isEmpty)

  }

  test("issue-14743: backrefConversion greedy-with-backoff per Java spec") {
    // (numCaptureGroups, replacement, expectedHasBackref, expectedConverted).
    // Java's `Matcher.appendReplacement` reads digits one at a time and stops as
    // soon as the running group index would exceed the capture-group count.
    // Note: literal "${...}" tokens are spelled with concatenation so scalastyle
    // doesn't flag them as missing string interpolation.
    val open = "$" + "{"
    val cases: Seq[(Int, String, Boolean, String)] = Seq(
      // 2 groups, "$12": stop after "1" (because 12 > 2); remaining "2" is literal.
      (2, "$12", true, open + "1}2"),
      // 20 groups, "$12": both digits consumed (12 <= 20).
      (20, "$12", true, open + "12}"),
      // 2 groups, "$123": stop after "1"; "23" trail as literals.
      (2, "$123", true, open + "1}23"),
      // 2 groups, "$2": one digit consumed.
      (2, "$2", true, open + "2}"),
      // 0 groups, "$1": legacy path -- emit ${1} so cuDF surfaces the error.
      (0, "$1", true, open + "1}"),
      // Java replacement strings treat `\digit` as the literal digit, not a backref.
      (2, "\\12", false, "\\12"),
      // No digits after `$` -- literal `$`.
      (2, "$a", false, "$a"),
      // `$0` is the whole-match backref and is always valid (cuDF supports group 0).
      (2, "$0", true, open + "0}"),
      // Leading zeroes participate in the Java greedy-with-backoff parse.
      (1, "$09", true, open + "0}9"),
      (0, "$01", true, open + "0}1"),
      (2, "$001", true, open + "1}"),
      // Numbers in the middle: "x$12y" with 2 groups -> "x${1}2y".
      (2, "x$12y", true, "x" + open + "1}2y"),
      // First digit alone would already exceed the count: fall back to the legacy
      // eagerly-greedy path so cuDF errors out as before (covered by
      // test_re_replace_backrefs_idx_out_of_bounds in regexp_test.py).
      (4, "[$5]", true, "[" + open + "5}]"),
      // Negative numCaptureGroups disables the greedy-with-backoff check (legacy
      // behavior preserved for callers that don't know the group count).
      (-1, "$12", true, open + "12}")
    )
    cases.foreach { case (numGroups, rep, expectedHas, expectedConv) =>
      val (hasBackref, converted) = GpuRegExpUtils.backrefConversion(rep, numGroups)
      assert(hasBackref == expectedHas,
        s"hasBackref mismatch for ($numGroups, $rep): got $hasBackref, want $expectedHas")
      assert(converted == expectedConv,
        s"converted mismatch for ($numGroups, $rep): got '$converted', want '$expectedConv'")
    }
  }

  test("issue-15060: replacement conversion only resolves raw user backrefs") {
    val open = "$" + "{"
    val raw = GpuRegExpUtils.backrefConversion("$1", 1)
    val alreadyBraced = GpuRegExpUtils.backrefConversion(open + "1}", 1)

    assert(raw._1)
    assert(raw._2 == open + "1}")
    assert(!alreadyBraced._1)
    assert(alreadyBraced._2 == open + "1}")
  }

  test("issue-15060: line-anchor replacement has no generated backref state") {
    // cuDF #22763 makes EXT_NEWLINE treat `\r\n` as a single line terminator for `$`, so the
    // transpiler emits a bare `$`. Replacement parsing therefore preserves only the user's raw
    // `$N` tokens, and conversion resolves them once against the Java-visible group count.
    val open = "$" + "{"
    val userPattern = "(T)(E)(S)(T)(T)(E)(S)(T)(T)(E)(S)(T)$"
    val userNumCaptureGroups =
      java.util.regex.Pattern.compile(userPattern).matcher("").groupCount()
    assert(userNumCaptureGroups == 12)

    // user replacement `$123$2` -> `$12` + literal `3` + `$2`, unchanged by transpilation.
    val (_, repl1) = new CudfRegexTranspiler(RegexReplaceMode)
      .getTranspiledAST(userPattern, None, Some("$123$2"))
    assert(repl1.get.parts.forall(_.isInstanceOf[RegexChar]))
    val (has1, conv1) =
      GpuRegExpUtils.backrefConversion(repl1.get.toRegexString, userNumCaptureGroups)
    assert(has1)
    assert(conv1 == open + "12}3" + open + "2}")

    // user replacement `$13` with only 12 user groups MUST back off to `$1` + literal `3`.
    val (_, repl2) = new CudfRegexTranspiler(RegexReplaceMode)
      .getTranspiledAST(userPattern, None, Some("$13"))
    val (has2, conv2) =
      GpuRegExpUtils.backrefConversion(repl2.get.toRegexString, userNumCaptureGroups)
    assert(has2)
    assert(conv2 == open + "1}3",
      s"expected user `$$13` to back off to `$${1}3`, got `$conv2`")
  }

  test("isSupportedStringReplacePattern classifies regex patterns correctly") {
    val cases = Seq(
      "A" -> true,
      "A*" -> false,
      "(A)" -> false,
      "A+" -> false)

    cases.foreach { case (pattern, expected) =>
      assert(GpuOverrides.isSupportedStringReplacePattern(pattern) == expected)
    }
  }
}
