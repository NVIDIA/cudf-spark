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

import java.io.{File, FileNotFoundException}
import java.nio.charset.StandardCharsets

import com.nvidia.spark.rapids.Arm.withResource
import org.apache.hadoop.fs.Path
import org.apache.hadoop.hive.ql.exec.vector.{BytesColumnVector, StructColumnVector}
import org.apache.orc.{CompressionKind, OrcFile, OrcProto, TypeDescription}

import org.apache.spark.SparkConf
import org.apache.spark.sql.execution.FileSourceScanExec
import org.apache.spark.sql.functions.col
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims.SparkSession
import org.apache.spark.sql.types.{DateType, IntegerType, LongType, StringType, StructField, StructType}

class OrcScanSuite extends SparkQueryCompareTestSuite {

  private val fileSplitsOrc = frameFromOrc("file-splits.orc")

  test("ORC compression size for combining") {
    assertResult(0)(
      OrcCommonFunctions.compressionSizeForCombining(CompressionKind.NONE, 64 * 1024))
    assertResult(0)(
      OrcCommonFunctions.compressionSizeForCombining(CompressionKind.NONE, 256 * 1024))
    assertResult(4096)(
      OrcCommonFunctions.compressionSizeForCombining(CompressionKind.ZLIB, 4096))
  }

  test("ORC synthetic PostScript clears stripe statistics length") {
    val sourcePostscript = OrcProto.PostScript.newBuilder()
      .setFooterLength(1)
      .setMetadataLength(2)
      .setStripeStatisticsLength(3)
      .build()

    val postscript = OrcCommonFunctions.buildPostscript(sourcePostscript, 42)

    assertResult(42)(postscript.getFooterLength)
    assertResult(0)(postscript.getMetadataLength)
    assert(!postscript.hasStripeStatisticsLength)
  }

  testSparkResultsAreEqual("Test ORC chunks", fileSplitsOrc,
    new SparkConf().set(RapidsConf.MAX_READER_BATCH_SIZE_ROWS.key, "2048")) {
    frame => frame.select(col("loan_id"), col("orig_interest_rate"), col("zip"))
  }

  testSparkResultsAreEqual("Test ORC count chunked by rows", fileSplitsOrc,
    new SparkConf().set(RapidsConf.MAX_READER_BATCH_SIZE_ROWS.key, "2048"))(frameCount)

  testSparkResultsAreEqual("Test ORC count chunked by bytes", fileSplitsOrc,
    new SparkConf().set(RapidsConf.MAX_READER_BATCH_SIZE_BYTES.key, "100"))(frameCount)

  // The read estimate is only consulted when there is no chunked reader, so the chunked reader
  // is turned off here to keep covering the byte limit path.
  testSparkResultsAreEqual("Test ORC count chunked by bytes using the read estimate",
    fileSplitsOrc,
    new SparkConf()
      .set(RapidsConf.CHUNKED_READER.key, "false")
      .set(RapidsConf.READER_USE_READ_ESTIMATE_FROM_SCHEMA.key, "true")
      .set(RapidsConf.MAX_READER_BATCH_SIZE_BYTES.key, "100"))(frameCount)

  testSparkResultsAreEqual("Test ORC count chunked by bytes skipping the read estimate",
    fileSplitsOrc,
    new SparkConf()
      .set(RapidsConf.CHUNKED_READER.key, "false")
      .set(RapidsConf.READER_USE_READ_ESTIMATE_FROM_SCHEMA.key, "false")
      .set(RapidsConf.MAX_READER_BATCH_SIZE_BYTES.key, "100"))(frameCount)

  testSparkResultsAreEqual("schema evolution with all top-level fields missing",
    frameFromOrcWithSchema("schema-can-prune.orc", StructType(Seq(
      StructField("missing", StringType))))) { frame => frame }

  private def writeCharAndVarcharOrc(spark: SparkSession, file: File): Unit = {
    val schema = TypeDescription.fromString("struct<c:char(8),v:varchar(8)>")
    val batch = schema.createRowBatch()
    val values = Seq("x\t  ", "x\n", "x ", "", "\t", " x \r\n ", "é\t", "1234567\t")
    batch.cols.foreach { column =>
      val strings = column.asInstanceOf[BytesColumnVector]
      values.zipWithIndex.foreach { case (value, i) =>
        strings.setVal(i, value.getBytes(StandardCharsets.UTF_8))
      }
      strings.noNulls = false
      strings.isNull(values.size) = true
    }
    batch.size = values.size + 1
    val options = OrcFile.writerOptions(spark.sparkContext.hadoopConfiguration).setSchema(schema)
    withResource(OrcFile.createWriter(new Path(file.toURI), options)) { writer =>
      writer.addRowBatch(batch)
    }
  }

  testSparkReadResultsAreEqual("ORC CHAR as STRING trims only trailing ASCII spaces",
    file => spark => spark.read.schema("c STRING, v STRING").orc(file.getCanonicalPath),
    writeCharAndVarcharOrc,
    conf = new SparkConf().set(SQLConf.USE_V1_SOURCE_LIST.key, "orc"),
    repart = 0,
    existClasses = "GpuFileSourceScanExec") { frame => frame }

  private def writeNestedEmptyStructOrc(spark: SparkSession, base: File): Unit = {
    assert(base.mkdirs())
    val schema = TypeDescription.createStruct().addField("name",
      TypeDescription.createStruct()
        .addField("empty", TypeDescription.createStruct()))
    val writer = OrcFile.createWriter(new Path(base.getCanonicalPath, "part-00000.orc"),
      OrcFile.writerOptions(spark.sparkContext.hadoopConfiguration).setSchema(schema))
    try {
      val batch = schema.createRowBatch()
      batch.size = 2
      val nameVector = batch.cols(0).asInstanceOf[StructColumnVector]
      nameVector.noNulls = false
      nameVector.isNull(1) = true
      writer.addRowBatch(batch)
    } finally {
      writer.close()
    }
  }

  testSparkReadResultsAreEqual("schema evolution through an empty physical struct",
    file => spark => spark.read.schema(StructType(Seq(
      StructField("name", StructType(Seq(StructField("missing", StringType)))))))
      .orc(file.getCanonicalPath),
    writeNestedEmptyStructOrc,
    existClasses = "GpuFileSourceScanExec") { frame => frame }

  testSparkResultsAreEqual("schema-can-prune dis-order read schema",
    frameFromOrcWithSchema("schema-can-prune.orc", StructType(Seq(
      StructField("c2_string", StringType),
      StructField("c3_long", LongType),
      StructField("c1_int", IntegerType))))) { frame => frame }

  testSparkResultsAreEqual("schema-can-prune dis-order read schema 1",
    frameFromOrcWithSchema("schema-can-prune.orc", StructType(Seq(
      StructField("c2_string", StringType),
      StructField("c1_int", IntegerType),
      StructField("c3_long", LongType))))) { frame => frame }

  testSparkResultsAreEqual("schema-can-prune dis-order read schema 2",
    frameFromOrcWithSchema("schema-can-prune.orc", StructType(Seq(
      StructField("c3_long", LongType),
      StructField("c2_string", StringType),
      StructField("c1_int", IntegerType))))) { frame => frame }

  testSparkResultsAreEqual("schema-can-prune dis-order read schema 3",
    frameFromOrcWithSchema("schema-can-prune.orc", StructType(Seq(
      StructField("c3_long", LongType),
      StructField("c2_string", StringType))))) { frame => frame }

  testSparkResultsAreEqual("schema-can-prune dis-order read schema 4",
    frameFromOrcWithSchema("schema-can-prune.orc", StructType(Seq(
      StructField("c2_string", StringType),
      StructField("c1_int", IntegerType))))) { frame => frame }

  testSparkResultsAreEqual("schema-can-prune dis-order read schema 5",
    frameFromOrcWithSchema("schema-can-prune.orc", StructType(Seq(
      StructField("c3_long", LongType),
      StructField("c1_int", IntegerType))))) { frame => frame }

  testSparkResultsAreEqual("schema-can-prune reordered columns reordered",
    frameFromOrcWithSchema("schema-cant-prune.orc",
        StructType(Seq(
          StructField("_col3", LongType),
          StructField("_col2", StringType),
          StructField("_col1", LongType))))) { frame => frame }

  test("ORC coalescing reader honors ignoreMissingFiles") {
    def collectAfterDeletingPlannedFiles(spark: SparkSession, checkGpu: Boolean): Seq[String] = {
      import spark.implicits._

      withTempPath { base =>
        val basePath = base.getCanonicalPath

        Seq("0").toDF("a").write.mode("overwrite").format("orc")
          .save(new Path(basePath, "second").toString)
        Seq("1").toDF("a").write.mode("overwrite").format("orc")
          .save(new Path(basePath, "fourth").toString)

        val firstPath = new Path(basePath, "first")
        val thirdPath = new Path(basePath, "third")
        val fs = thirdPath.getFileSystem(spark.sessionState.newHadoopConf())

        Seq("2").toDF("a").write.mode("overwrite").format("orc").save(firstPath.toString)
        Seq("3").toDF("a").write.mode("overwrite").format("orc").save(thirdPath.toString)

        val filesToDelete = Seq(firstPath, thirdPath).flatMap { path =>
          fs.listStatus(path).filter(_.isFile).map(_.getPath)
        }
        val df = spark.read.format("orc").load(
          firstPath.toString,
          new Path(basePath, "second").toString,
          thirdPath.toString,
          new Path(basePath, "fourth").toString)
        val hasGpuScan = df.queryExecution.executedPlan.collect {
          case scan: GpuFileSourceScanExec =>
            scan.selectedPartitions
            true
          case scan: FileSourceScanExec =>
            scan.selectedPartitions
            false
        }
        assert(hasGpuScan.nonEmpty, "ORC read does not have a file source scan")
        if (checkGpu) {
          assert(hasGpuScan.contains(true), "ORC read is not running on GPU")
        }

        filesToDelete.foreach(file => fs.delete(file, false))
        assert(fs.delete(thirdPath, true))

        df.collect().map(_.getString(0)).sorted.toSeq
      }
    }

    val conf = new SparkConf()
      .set(SQLConf.USE_V1_SOURCE_LIST.key, "orc")
      .set(SQLConf.IGNORE_MISSING_FILES.key, "true")
      .set(RapidsConf.ORC_READER_TYPE.key, RapidsReaderType.COALESCING.toString)

    // The Databricks CPU reader fails on the missing files despite ignoreMissingFiles
    if (!isDatabricksRuntime) {
      val cpuResult =
        withCpuSparkSession(collectAfterDeletingPlannedFiles(_, checkGpu = false), conf)
      assertResult(Seq("0", "1"))(cpuResult)
    }
    val gpuResult = withGpuSparkSession(collectAfterDeletingPlannedFiles(_, checkGpu = true), conf)
    assertResult(Seq("0", "1"))(gpuResult)
  }

  test("ORC coalescing reader caps batches when no requested column is in the files") {
    val schema = new StructType().add("b", LongType).add("c", LongType)
    val conf = new SparkConf()
      .set(SQLConf.USE_V1_SOURCE_LIST.key, "orc")
      .set(RapidsConf.ORC_READER_TYPE.key, RapidsReaderType.COALESCING.toString)
      .set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "2000")
      .set("spark.sql.adaptive.enabled", "false")
      .set("spark.sql.files.maxPartitionBytes", "1g")
      .set("spark.sql.files.minPartitionNum", "1")
    withTempPath { dir =>
      val paths = (0 until 3).map(i => s"${dir.getCanonicalPath}/f$i")
      withCpuSparkSession { spark =>
        paths.foreach { p =>
          spark.range(0, 3000, 1, 1).selectExpr("CAST(0 AS INT) AS a").write.orc(p)
        }
      }
      val expected = withCpuSparkSession(
        _.read.schema(schema).orc(paths: _*).collect().map(_.toString).toSeq, conf)
      withGpuSparkSession({ spark =>
        val df = spark.read.schema(schema).orc(paths: _*)
        val scan = df.queryExecution.executedPlan.collect {
          case scan: GpuFileSourceScanExec => scan
        }.head
        val batchRows = scan.executeColumnar().mapPartitions(
          _.map { b => try b.numRows() finally b.close() }).collect()
        val rapidsConf = new RapidsConf(spark.sessionState.conf)
        val cap = GpuNullBatchIterator.maxRows(schema, rapidsConf.maxReadBatchSizeRows,
          rapidsConf.gpuTargetBatchSizeBytes)
        assert(cap < 3000, s"the test needs a cap below the file size, got $cap")
        assert(batchRows.sum == 9000L)
        assert(batchRows.forall(_ <= cap), s"batches over the cap of $cap: ${batchRows.toSeq}")
        assert(df.collect().map(_.toString).toSeq == expected)
      }, conf)
    }
  }

  private def causedByFileNotFound(t: Throwable): Boolean =
    Iterator.iterate(t)(_.getCause).takeWhile(_ != null)
      .exists(_.isInstanceOf[FileNotFoundException])

  test("ORC coalescing reader throws FileNotFoundException when ignoreMissingFiles is false") {
    def collectAfterDeletingPlannedFiles(spark: SparkSession, checkGpu: Boolean): Unit = {
      import spark.implicits._

      withTempPath { base =>
        val basePath = base.getCanonicalPath

        Seq("0").toDF("a").write.mode("overwrite").format("orc")
          .save(new Path(basePath, "second").toString)
        Seq("1").toDF("a").write.mode("overwrite").format("orc")
          .save(new Path(basePath, "fourth").toString)

        val firstPath = new Path(basePath, "first")
        val thirdPath = new Path(basePath, "third")
        val fs = thirdPath.getFileSystem(spark.sessionState.newHadoopConf())

        Seq("2").toDF("a").write.mode("overwrite").format("orc").save(firstPath.toString)
        Seq("3").toDF("a").write.mode("overwrite").format("orc").save(thirdPath.toString)

        val filesToDelete = Seq(firstPath, thirdPath).flatMap { path =>
          fs.listStatus(path).filter(_.isFile).map(_.getPath)
        }
        val df = spark.read.format("orc").load(
          firstPath.toString,
          new Path(basePath, "second").toString,
          thirdPath.toString,
          new Path(basePath, "fourth").toString)
        val hasGpuScan = df.queryExecution.executedPlan.collect {
          case scan: GpuFileSourceScanExec =>
            scan.selectedPartitions
            true
          case scan: FileSourceScanExec =>
            scan.selectedPartitions
            false
        }
        assert(hasGpuScan.nonEmpty, "ORC read does not have a file source scan")
        if (checkGpu) {
          assert(hasGpuScan.contains(true), "ORC read is not running on GPU")
        }

        filesToDelete.foreach(file => fs.delete(file, false))
        assert(fs.delete(thirdPath, true))

        val e = intercept[Exception](df.collect())
        assert(causedByFileNotFound(e),
          s"Expected a FileNotFoundException when ignoreMissingFiles=false, but got: $e")
      }
    }

    val conf = new SparkConf()
      .set(SQLConf.USE_V1_SOURCE_LIST.key, "orc")
      .set(SQLConf.IGNORE_MISSING_FILES.key, "false")
      .set(RapidsConf.ORC_READER_TYPE.key, RapidsReaderType.COALESCING.toString)

    withCpuSparkSession(collectAfterDeletingPlannedFiles(_, checkGpu = false), conf)
    withGpuSparkSession(collectAfterDeletingPlannedFiles(_, checkGpu = true), conf)
  }

  /**
   *
   * The calendar of hybrid-Julian-calendar.orc file is hybrid Julian Gregorian
   * This file has one date column one row, value is 1582-10-03
   * When specify "orc.proleptic.gregorian" calendar to filter the file with c1 >= 1582-10-03,
   * then no result returned. Because of 1582-10-03 in hybrid calender
   * is actually 1582-09-23 in proleptic Gregorian calendar.
   */
  ignore("test hybrid Julian Gregorian calendar vs proleptic Gregorian calendar") {
    // After Spark 3.1.1, Orc failed to prune when converting Hybrid calendar to Proleptic calendar
    // Orc bug: https://issues.apache.org/jira/browse/ORC-1083

    withCpuSparkSession(spark => {
      val df = frameFromOrcWithSchema("hybrid-Julian-calendar.orc",
        StructType(Seq(StructField("c1", DateType))))(spark)
      val ret = df.collect()
      ret.length == 1
      assert(ret(0).toString() == "[1582-10-03]")
    })

    def check(spark: SparkSession) = {
      val df = frameFromOrcWithSchema("hybrid-Julian-calendar.orc",
        StructType(Seq(StructField("c1", DateType))))(spark)
      df.createOrReplaceTempView("df1")
      // should not have data, if orc.proleptic.gregorian is specified
      val ret = spark.sql("select c1 from df1 where c1 >= to_date('1582-10-03', 'yyyy-MM-dd') ")
          .collect()
      assert(ret.isEmpty)
    }

    val conf: SparkConf = new SparkConf()
    // indicate convert to proleptic Gregorian calendar
    conf.set("orc.proleptic.gregorian", "true")

    // both cpu and gpu should return empty
    withGpuSparkSession(check, conf)
    withCpuSparkSession(check, conf)
  }

  test("gpuOutputBatchBytes metric is recorded for ORC scan") {
    withGpuSparkSession({ spark =>
      val df = frameFromOrc("file-splits.orc")(spark)
      val rows = df.collect()
      val scan = df.queryExecution.executedPlan
        .find(_.metrics.contains(GpuMetric.GPU_OUTPUT_BATCH_BYTES))
      assert(scan.isDefined)
      // Physical device width per row from cudf; variable-width types report 0.
      val bytesPerRow = df.schema.fields
        .map(f => GpuColumnVector.getRapidsType(f.dataType).getSizeInBytes).sum
      val minBytes = rows.length.toLong * bytesPerRow
      assert(scan.get.metrics(GpuMetric.GPU_OUTPUT_BATCH_BYTES).value >= minBytes)
    })
  }

}
