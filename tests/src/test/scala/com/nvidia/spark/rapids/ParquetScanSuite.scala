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

import java.io.{FileNotFoundException, IOException}
import java.net.URI
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger

import com.nvidia.spark.rapids.delta.{DeltaProvider, NoDeltaProvider}
import com.nvidia.spark.rapids.spill.SpillFramework
import org.apache.hadoop.fs.{FSDataInputStream, Path, RawLocalFileSystem}
import org.mockito.Mockito.when
import org.scalatestplus.mockito.MockitoSugar.mock

import org.apache.spark.SparkConf
import org.apache.spark.sql.execution.FileSourceScanExec
import org.apache.spark.sql.execution.datasources.parquet.ParquetFileFormat
import org.apache.spark.sql.functions.col
import org.apache.spark.sql.rapids.{ExternalSourceBase, GpuFileSourceScanExec}
import org.apache.spark.sql.types.{DateType, IntegerType, LongType, StringType, StructField,
  StructType, TimestampType}

/** Stands in for a ParquetFileFormat subclass, such as Delta's, that no provider claims. */
class UnclaimedParquetFileFormat extends ParquetFileFormat

/**
 * Local FileSystem that allows the initial footer open of a matching file (single tail-prefetch
 * readTail in ParquetFooterUtils.readFooterBufferFromInputFile) and fails the subsequent
 * data-range open to deterministically test mid-read missing/corrupt files.
 */
class FailOnDataOpenLocalFileSystem extends RawLocalFileSystem {
  override def getScheme: String = FailOnDataOpenLocalFileSystem.SCHEME

  override def getUri: URI = URI.create(s"${FailOnDataOpenLocalFileSystem.SCHEME}:///")

  override def open(f: Path, bufferSize: Int): FSDataInputStream = {
    val pathStr = f.toUri.getPath
    val count = FailOnDataOpenLocalFileSystem.openCounts
      .computeIfAbsent(pathStr, _ => new AtomicInteger(0))
      .incrementAndGet()
    val failSubstrings = Option(getConf.get(FailOnDataOpenLocalFileSystem.FAIL_PATHS_KEY))
      .map(_.split(",").filter(_.nonEmpty).toSeq)
      .getOrElse(Seq.empty)
    val failOpenNum = getConf.getInt(FailOnDataOpenLocalFileSystem.FAIL_OPEN_NUM_KEY, 2)
    if (count >= failOpenNum && failSubstrings.exists(pathStr.contains)) {
      val mode = getConf.get(FailOnDataOpenLocalFileSystem.FAIL_MODE_KEY, "missing")
      if (mode == "corrupt") {
        throw new IOException(s"Simulated corrupt read on open #$count: $f")
      } else {
        throw new FileNotFoundException(s"Simulated missing file on open #$count: $f")
      }
    }
    super.open(f, bufferSize)
  }
}

object FailOnDataOpenLocalFileSystem {
  val SCHEME = "failondataopen"
  val FAIL_PATHS_KEY = "rapids.test.failOnDataOpen.paths"
  val FAIL_MODE_KEY = "rapids.test.failOnDataOpen.mode"
  val FAIL_OPEN_NUM_KEY = "rapids.test.failOnDataOpen.openNum"
  val openCounts = new ConcurrentHashMap[String, AtomicInteger]()
}

class ParquetScanSuite extends SparkQueryCompareTestSuite {
  private val fileSplitsParquet = frameFromParquet("file-splits.parquet")

  test("early close of a combining multithreaded Parquet reader releases deferred files") {
    withTempPath { dir =>
      val path = dir.getCanonicalPath
      withCpuSparkSession { spark =>
        // Both files have physical data, but their different clipped schemas prevent combining.
        spark.range(0, 1000, 1, 1).toDF("a").write.parquet(s"$path/key=0")
        spark.range(0, 10, 1, 1).selectExpr("id AS a", "id AS b")
          .write.parquet(s"$path/key=1")
      }
      val conf = new SparkConf()
        .set(RapidsConf.PARQUET_READER_TYPE.key, "MULTITHREADED")
        .set(RapidsConf.READER_MULTITHREADED_COMBINE_THRESHOLD.key, "64m")
        .set(RapidsConf.READER_MULTITHREADED_READ_KEEP_ORDER.key, "true")
        .set("spark.sql.sources.useV1SourceList", "parquet")
        .set("spark.sql.files.maxPartitionBytes", "1g")
        .set("spark.sql.files.minPartitionNum", "1")
        .set("spark.rapids.sql.exec.CollectLimitExec", "false")
        .set(RapidsConf.TEST_ALLOWED_NONGPU.key, "CollectLimitExec")
      withGpuSparkSession({ spark =>
        val hostHandlesBefore = SpillFramework.stores.hostStore.numHandles
        val df = spark.read.option("mergeSchema", "true").parquet(path).limit(1)
        val scans = df.queryExecution.executedPlan.collect {
          case scan: GpuFileSourceScanExec => scan
        }
        assert(scans.size == 1, "Expected one GPU Parquet scan")
        assert(df.inputFiles.length == 2)
        assert(scans.head.inputRDD.getNumPartitions == 1)
        scans.head.readerFactory match {
          case factory: MultiFilePartitionReaderFactoryBase =>
            assert(factory.useMultiThread(Array(path)))
          case other => fail(s"Expected a multithreaded reader factory, got $other")
        }
        assert(df.collect().length == 1)
        // Ordered combining reads both files before decoding. LIMIT consumes only the first
        // group, so closing the reader must release the other file's deferred host buffer.
        assert(scans.head.metrics(GpuMetric.NUM_OUTPUT_BATCHES).value == 1)
        assert(SpillFramework.stores.hostStore.numHandles == hostHandlesBefore)
      }, conf)
    }
  }

  private val missingColsSchema = new StructType()
    .add("b", LongType).add("c", LongType).add("key", IntegerType)

  // None of the requested data columns exist in these files, so nothing is decoded and the
  // reader builds null batches, which must still be capped like decoded batches.
  private def withMissingColsData(f: String => Unit): Unit = withTempPath { dir =>
    val path = dir.getCanonicalPath
    withCpuSparkSession { spark =>
      (0 until 3).foreach { key =>
        spark.range(0, 3000, 1, 1).selectExpr("CAST(0 AS INT) AS a")
          .write.parquet(s"$path/key=$key")
      }
    }
    f(path)
  }

  private def missingColsConf(readerType: String, extra: (String, String)*): SparkConf = {
    val conf = new SparkConf()
      .set(RapidsConf.PARQUET_READER_TYPE.key, readerType)
      .set("spark.sql.sources.useV1SourceList", "parquet")
      .set("spark.sql.adaptive.enabled", "false")
      .set("spark.sql.files.maxPartitionBytes", "1g")
      .set("spark.sql.files.minPartitionNum", "1")
      .set(RapidsConf.READER_MULTITHREADED_READ_KEEP_ORDER.key, "true")
      .set(RapidsConf.READER_MULTITHREADED_COMBINE_THRESHOLD.key, "64m")
      .set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "2000")
    extra.foreach { case (k, v) => conf.set(k, v) }
    conf
  }

  for (readerType <- Seq("PERFILE", "COALESCING", "MULTITHREADED");
      (name, extra) <- Seq(
        "byte target" -> Seq.empty[(String, String)],
        // A byte target large enough that the row limit, not the bytes, sets the cap
        "row limit" -> Seq(RapidsConf.MAX_READER_BATCH_SIZE_ROWS.key -> "700",
          RapidsConf.GPU_BATCH_SIZE_BYTES.key -> "1g"),
        "OOM injection" -> Seq(RapidsConf.TEST_RETRY_OOM_INJECTION_MODE.key -> "type=GPU"))) {
    test(s"metadata-only Parquet reads are capped, $readerType, $name") {
      withMissingColsData { path =>
        val conf = missingColsConf(readerType, extra: _*)
        val expected = withCpuSparkSession(
          _.read.schema(missingColsSchema).parquet(path).collect(), conf)
        withGpuSparkSession({ spark =>
          val df = spark.read.schema(missingColsSchema).parquet(path)
          val scan = df.queryExecution.executedPlan.collect {
            case scan: GpuFileSourceScanExec => scan
          }.head
          val rows = df.collect()
          assert(rows.length == 9000)
          assert(rows.forall(r => r.isNullAt(0) && r.isNullAt(1)))
          assert(rows.groupBy(_.getInt(2)).mapValues(_.length).toMap ==
            Map(0 -> 3000, 1 -> 3000, 2 -> 3000))
          assert(rows.map(_.toString).sorted.toSeq == expected.map(_.toString).sorted.toSeq)

          val rapidsConf = new RapidsConf(spark.sessionState.conf)
          val cap = GpuNullBatchIterator.maxRows(missingColsSchema,
            rapidsConf.maxReadBatchSizeRows, rapidsConf.gpuTargetBatchSizeBytes)
          assert(cap < 3000, s"the test needs a cap below the file size, got $cap")
          if (name == "row limit") {
            assert(cap == 700, s"the row limit should set the cap, got $cap")
          }
          // Before the fix this was one batch per file, or one for everything.
          val batchRows = scan.executeColumnar().mapPartitions(
            _.map { b => try b.numRows() finally b.close() }).collect()
          assert(batchRows.sum == 9000L)
          assert(batchRows.forall(_ <= cap), s"batches over the cap of $cap: ${batchRows.toSeq}")
        }, conf)
      }
    }
  }

  for (readerType <- Seq("PERFILE", "COALESCING", "MULTITHREADED")) {
    // No data column is read at all, so the batches only get partition columns on the GPU
    test(s"partition-only Parquet reads work without data columns, $readerType") {
      withMissingColsData { path =>
        val conf = missingColsConf(readerType)
        val run = (spark: org.apache.spark.sql.SparkSession) =>
          spark.read.schema(missingColsSchema).parquet(path).select("key")
            .groupBy("key").count().collect().map(_.toString).sorted.toSeq
        assert(withGpuSparkSession(run, conf) == withCpuSparkSession(run, conf))
      }
    }

    test(s"LIMIT on a metadata-only Parquet read stops early, $readerType") {
      withMissingColsData { path =>
        withGpuSparkSession({ spark =>
          val df = spark.read.schema(missingColsSchema).parquet(path).limit(1)
          val plan = df.queryExecution.executedPlan
          val scans = plan.collect { case scan: GpuFileSourceScanExec => scan }
          assert(scans.length == 1, plan.toString)
          assert(scans.head.inputRDD.getNumPartitions == 1, plan.toString)
          val rapidsConf = new RapidsConf(spark.sessionState.conf)
          val cap = GpuNullBatchIterator.maxRows(missingColsSchema,
            rapidsConf.maxReadBatchSizeRows, rapidsConf.gpuTargetBatchSizeBytes)
          assert(cap < 9000, s"the test needs a cap below the row count, got $cap")
          assert(df.collect().length == 1)
          // The scan has 9000 rows, but LIMIT 1 only needed the first capped batch
          val rows = scans.head.metrics(GpuMetric.NUM_OUTPUT_ROWS).value
          assert(rows >= 1 && rows <= cap, s"$rows rows produced for LIMIT 1 with a cap of $cap")
        }, missingColsConf(readerType)
          .set("spark.rapids.sql.exec.CollectLimitExec", "false")
          .set(RapidsConf.TEST_ALLOWED_NONGPU.key, "CollectLimitExec"))
      }
    }
  }

  testSparkResultsAreEqual("Test Parquet with row chunks", fileSplitsParquet,
    conf = new SparkConf().set(RapidsConf.MAX_READER_BATCH_SIZE_ROWS.key, "100")) {
    frame => frame.select(col("*"))
  }

  testSparkResultsAreEqual("Test Parquet with byte chunks", fileSplitsParquet,
    conf = new SparkConf().set(RapidsConf.MAX_READER_BATCH_SIZE_BYTES.key, "100")) {
    frame => frame.select(col("*"))
  }

  // The read estimate is only consulted when there is no chunked reader, so the chunked reader
  // is turned off here to keep covering the byte limit path.
  testSparkResultsAreEqual("Test Parquet with byte chunks using the read estimate",
    fileSplitsParquet,
    conf = new SparkConf()
      .set(RapidsConf.CHUNKED_READER.key, "false")
      .set(RapidsConf.READER_USE_READ_ESTIMATE_FROM_SCHEMA.key, "true")
      .set(RapidsConf.MAX_READER_BATCH_SIZE_BYTES.key, "100")) {
    frame => frame.select(col("*"))
  }

  testSparkResultsAreEqual("Test Parquet with byte chunks skipping the read estimate",
    fileSplitsParquet,
    conf = new SparkConf()
      .set(RapidsConf.CHUNKED_READER.key, "false")
      .set(RapidsConf.READER_USE_READ_ESTIMATE_FROM_SCHEMA.key, "false")
      .set(RapidsConf.MAX_READER_BATCH_SIZE_BYTES.key, "100")) {
    frame => frame.select(col("*"))
  }

  // Eventually it would be nice to move this to the integration tests,
  // but the file it depends on is used in other tests too.
  testSparkResultsAreEqual("Test Parquet timestamps and dates",
    frameFromParquet("timestamp-date-test.parquet")) {
    frame => frame.select(col("*"))
  }

  // Column schema of decimal-test.parquet is: [c_0: decimal(18, 0), c_1: decimal(7, 3),
  // c_2: decimal(10, 10), c_3: decimal(15, 12), c_4: int64, c_5: float]
  testSparkResultsAreEqual("Test Parquet decimal stored as INT32/64",
    frameFromParquet("decimal-test.parquet")) {
    frame => frame.select(col("*"))
  }

  // Column schema of decimal-test-legacy.parquet is: [c_0: decimal(18, 0), c_1: decimal(7, 3),
  // c_2: decimal(10, 10), c_3: decimal(15, 12), c_4: int64, c_5: float]
  testSparkResultsAreEqual("Test Parquet decimal stored as FIXED_LEN_BYTE_ARRAY",
    frameFromParquet("decimal-test-legacy.parquet")) {
    frame => frame.select(col("*"))
  }

  testSparkResultsAreEqual("parquet dis-order read schema",
    frameFromParquetWithSchema("disorder-read-schema.parquet", StructType(Seq(
      StructField("c2_string", StringType),
      StructField("c3_long", LongType),
      StructField("c1_int", IntegerType))))) { frame => frame }

  testSparkResultsAreEqual("parquet dis-order read schema 1",
    frameFromParquetWithSchema("disorder-read-schema.parquet", StructType(Seq(
      StructField("c2_string", StringType),
      StructField("c1_int", IntegerType),
      StructField("c3_long", LongType))))) { frame => frame }

  testSparkResultsAreEqual("parquet dis-order read schema 2",
    frameFromParquetWithSchema("disorder-read-schema.parquet", StructType(Seq(
      StructField("c3_long", LongType),
      StructField("c2_string", StringType),
      StructField("c1_int", IntegerType))))) { frame => frame }

  testSparkResultsAreEqual("parquet dis-order read schema 3",
    frameFromParquetWithSchema("disorder-read-schema.parquet", StructType(Seq(
      StructField("c3_long", LongType),
      StructField("c2_string", StringType))))) { frame => frame }

  testSparkResultsAreEqual("parquet dis-order read schema 4",
    frameFromParquetWithSchema("disorder-read-schema.parquet", StructType(Seq(
      StructField("c2_string", StringType),
      StructField("c1_int", IntegerType))))) { frame => frame }

  testSparkResultsAreEqual("parquet dis-order read schema 5",
    frameFromParquetWithSchema("disorder-read-schema.parquet", StructType(Seq(
      StructField("c3_long", LongType),
      StructField("c1_int", IntegerType))))) { frame => frame }

  /**
   * Schema of nested-unsigned.parquet is:
   *
   * message root {
   *   required int32 a (UINT_8);
   *   required int32 b (UINT_16);
   *   required int32 c (UINT_32);
   *   required group g {
   *     required int32 c1 (UINT_8);
   *     required int32 c2 (UINT_16);
   *     required int32 c3 (UINT_32);
   *   }
   *   required group m1 (MAP) {
   *     repeated group key_value {
   *       required int32 key (UINT_8);
   *       optional int32 value (UINT_8);
   *     }
   *   }
   *   required group m2 (MAP) {
   *     repeated group key_value {
   *       required int32 key (UINT_16);
   *       optional int32 value (UINT_16);
   *     }
   *   }
   *   required group m3 (MAP) {
   *     repeated group key_value {
   *       required int32 key (UINT_32);
   *       optional int32 value (UINT_32);
   *     }
   *   }
   *   optional group m4 (MAP) {
   *     repeated group key_value {
   *       required int32 key (UINT_32);
   *       required group value {
   *         required int32 c1 (UINT_8);
   *         required int32 c2 (UINT_16);
   *         required int32 c3 (UINT_32);
   *       }
   *     }
   *   }
   * }
   *
   * converted to Spark schema
   *
   * >>> df.printSchema()
   * root
   *  |-- a: short (nullable = true)
   *  |-- b: integer (nullable = true)
   *  |-- c: long (nullable = true)
   *  |-- g: struct (nullable = true)
   *  |    |-- c1: short (nullable = true)
   *  |    |-- c2: integer (nullable = true)
   *  |    |-- c3: long (nullable = true)
   *  |-- m1: map (nullable = true)
   *  |    |-- key: short
   *  |    |-- value: short (valueContainsNull = true)
   *  |-- m2: map (nullable = true)
   *  |    |-- key: integer
   *  |    |-- value: integer (valueContainsNull = true)
   *  |-- m3: map (nullable = true)
   *  |    |-- key: long
   *  |    |-- value: long (valueContainsNull = true)
   *  |-- m4: map (nullable = true)
   *  |    |-- key: long
   *  |    |-- value: struct (valueContainsNull = true)
   *  |    |    |-- c1: short (nullable = true)
   *  |    |    |-- c2: integer (nullable = true)
   *  |    |    |-- c3: long (nullable = true)
   *
   */
  testSparkResultsAreEqual("Test Parquet nested unsigned int: uint8, uint16, uint32",
    frameFromParquet("nested-unsigned.parquet"),
    // CPU version throws an exception when Spark < 3.2, so skip when Spark < 3.2.
    // The exception is like "Parquet type not supported: INT32 (UINT_8)"
    assumeCondition = (_ => (VersionUtils.isSpark320OrLater, "Spark version not 3.2.0+"))) {
    frame => frame.select(col("*"))
  }
  
  /**
   * A malformed version of nested-unsigned.parquet is, which should throw.
   */
  test("Test Parquet nested unsigned int malformed: uint8, uint16, uint32"){
    assumeSpark320orLater
    try {
      withGpuSparkSession(spark => {
        frameFromParquet("nested-unsigned-malformed.parquet")(spark).collect
      })
      fail("Did not receive an expected exception from cudf")
    } catch {
      case e: Exception =>
        if (!exceptionContains(e, "Encountered malformed")) {
          throw e
        }
    }
  }

  /**
   * Parquet file with 2 columns
   * <simple_uint64, UINT64>
   * <arr_uint64, array(UINT64)>
   */

  testSparkResultsAreEqual("Test Parquet unsigned int: uint64",
    frameFromParquet("test_unsigned64.parquet"),
    // CPU version throws an exception when Spark < 3.2, so skip when Spark < 3.2.
    // The exception is like "Parquet type not supported: INT32 (UINT_8)"
    assumeCondition = (_ => (VersionUtils.isSpark320OrLater, "Spark version not 3.2.0+"))) {
    frame => frame.select(col("*"))
  }

  test("gpuOutputBatchBytes metric is recorded for Parquet scan") {
    withGpuSparkSession({ spark =>
      val df = frameFromParquet("file-splits.parquet")(spark)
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

  testGpuFallback("unclaimed ParquetFileFormat subclass scan falls back to CPU",
    "FileSourceScanExec",
    spark => spark.read.format(classOf[UnclaimedParquetFileFormat].getName)
      .load(TestResourceFinder.getResourcePath("file-splits.parquet")),
    execsAllowedNonGpu = Seq("FileSourceScanExec")) {
    frame => frame
  }

  test("claimed ParquetFileFormat subclass is not rejected by tagUnclaimedParquetSubclass") {
    withCpuSparkSession { spark =>
      val df = spark.read.format(classOf[UnclaimedParquetFileFormat].getName)
        .load(TestResourceFinder.getResourcePath("file-splits.parquet"))
      val scan = df.queryExecution.sparkPlan.collectFirst {
        case s: FileSourceScanExec => s
      }.getOrElse(fail("Expected FileSourceScanExec"))
      val conf = new RapidsConf(spark.sessionState.conf)

      val claimingProvider = mock[DeltaProvider]
      when(claimingProvider.isSupportedFormat(classOf[UnclaimedParquetFileFormat]))
        .thenReturn(true)
      val claimingSource = new ExternalSourceBase {
        override protected lazy val deltaProvider: DeltaProvider = claimingProvider
        override lazy val hasSparkAvroJar: Boolean = false
      }
      val claimedMeta = GpuOverrides.wrapPlan(scan, conf, None)
        .asInstanceOf[SparkPlanMeta[FileSourceScanExec]]
      claimedMeta.initReasons()
      claimingSource.tagUnclaimedParquetSubclass(claimedMeta)
      assert(claimedMeta.canThisBeReplaced)

      val unclaimedSource = new ExternalSourceBase {
        override protected lazy val deltaProvider: DeltaProvider = NoDeltaProvider
        override lazy val hasSparkAvroJar: Boolean = false
      }
      val unclaimedMeta = GpuOverrides.wrapPlan(scan, conf, None)
        .asInstanceOf[SparkPlanMeta[FileSourceScanExec]]
      unclaimedMeta.initReasons()
      unclaimedSource.tagUnclaimedParquetSubclass(unclaimedMeta)
      assert(!unclaimedMeta.canThisBeReplaced)
    }
  }

  private def withFailOnDataOpenFs[T](
      spark: org.apache.spark.sql.SparkSession,
      failPaths: String,
      mode: String)(body: => T): T = {
    val hconf = spark.sparkContext.hadoopConfiguration
    val implKey = s"fs.${FailOnDataOpenLocalFileSystem.SCHEME}.impl"
    val disableCacheKey = s"fs.${FailOnDataOpenLocalFileSystem.SCHEME}.impl.disable.cache"
    val keys = Seq(implKey, disableCacheKey,
      FailOnDataOpenLocalFileSystem.FAIL_PATHS_KEY,
      FailOnDataOpenLocalFileSystem.FAIL_MODE_KEY,
      FailOnDataOpenLocalFileSystem.FAIL_OPEN_NUM_KEY)
    val prev = keys.map(k => k -> Option(hconf.get(k)))
    FailOnDataOpenLocalFileSystem.openCounts.clear()
    hconf.set(implKey, classOf[FailOnDataOpenLocalFileSystem].getName)
    hconf.set(disableCacheKey, "true")
    hconf.set(FailOnDataOpenLocalFileSystem.FAIL_PATHS_KEY, failPaths)
    hconf.set(FailOnDataOpenLocalFileSystem.FAIL_MODE_KEY, mode)
    // ParquetFooterUtils.readFooterBufferFromInputFile reads small footers in a single
    // tail-prefetch open; open #2 is the data-range copy in ParquetCopyBlocksRunner /
    // MultiFileCloudParquetPartitionReader.
    hconf.setInt(FailOnDataOpenLocalFileSystem.FAIL_OPEN_NUM_KEY, 2)
    try {
      body
    } finally {
      prev.foreach {
        case (k, Some(v)) => hconf.set(k, v)
        case (k, None) => hconf.unset(k)
      }
      FailOnDataOpenLocalFileSystem.openCounts.clear()
    }
  }

  test("coalescing Parquet reader aligns partition values when first file disappears on data " +
      "read") {
    withTempPath { dir =>
      val path = dir.getCanonicalPath
      withCpuSparkSession { spark =>
        // Make p=1 strictly larger so Spark sorts it first in the single coalesced FilePartition.
        spark.range(10, 1010, 1, 1).write.parquet(s"$path/p=1")
        spark.range(20, 22, 1, 1).write.parquet(s"$path/p=2")
        spark.range(30, 32, 1, 1).write.parquet(s"$path/p=3")
      }
      val conf = new SparkConf()
        .set(RapidsConf.PARQUET_READER_TYPE.key, "COALESCING")
        .set("spark.sql.files.ignoreMissingFiles", "true")
        .set("spark.sql.sources.useV1SourceList", "parquet")
        .set("spark.sql.files.maxPartitionBytes", "1g")
        .set("spark.sql.files.minPartitionNum", "1")
      val schema = StructType(Seq(
        StructField("id", LongType, nullable = true),
        StructField("p", IntegerType, nullable = true)))
      withGpuSparkSession({ spark =>
        withFailOnDataOpenFs(spark, "/p=1/", "missing") {
          val hostHandlesBefore = SpillFramework.stores.hostStore.numHandles
          val df = spark.read.schema(schema)
            .parquet(s"${FailOnDataOpenLocalFileSystem.SCHEME}://$path")
          val scans = df.queryExecution.executedPlan.collect {
            case scan: GpuFileSourceScanExec => scan
          }
          assert(scans.size == 1, "Expected one GPU Parquet scan")
          assert(scans.head.inputRDD.getNumPartitions == 1)
          scans.head.readerFactory match {
            case factory: MultiFilePartitionReaderFactoryBase =>
              assert(!factory.useMultiThread(Array(
                s"${FailOnDataOpenLocalFileSystem.SCHEME}://$path")),
                "Expected COALESCING reader for ignoreMissingFiles=true")
            case other => fail(s"Expected MultiFilePartitionReaderFactoryBase, got $other")
          }
          val rows = df.collect().map(r => (r.getLong(0), r.getInt(1))).toSet
          assert(rows === Set((20L, 2), (21L, 2), (30L, 3), (31L, 3)))
          assert(FailOnDataOpenLocalFileSystem.openCounts.entrySet().stream()
            .anyMatch(e => e.getKey.contains("/p=1/") && e.getValue.get() == 2),
            "Expected p=1 to succeed footer open and fail on open #2 (data copy)")
          assert(FailOnDataOpenLocalFileSystem.openCounts.entrySet().stream()
            .anyMatch(e => e.getKey.contains("/p=2/") && e.getValue.get() == 2))
          assert(SpillFramework.stores.hostStore.numHandles == hostHandlesBefore)
        }
      }, conf)
    }
  }

  test("coalescing Parquet reader aligns partition values when middle file disappears on data " +
      "read") {
    withTempPath { dir =>
      val path = dir.getCanonicalPath
      withCpuSparkSession { spark =>
        // Size files strictly descending (p=1 > p=2 > p=3) so Spark sorts p=2 into the middle
        // of the single coalesced FilePartition.
        spark.range(10, 5010, 1, 1).write.parquet(s"$path/p=1")
        spark.range(20, 1020, 1, 1).write.parquet(s"$path/p=2")
        spark.range(30, 32, 1, 1).write.parquet(s"$path/p=3")
      }
      def parquetSize(subDir: String): Long = {
        new java.io.File(s"$path/$subDir").listFiles()
          .filter(_.getName.endsWith(".parquet"))
          .map(_.length())
          .sum
      }
      assert(parquetSize("p=1") > parquetSize("p=2") && parquetSize("p=2") > parquetSize("p=3"))
      val conf = new SparkConf()
        .set(RapidsConf.PARQUET_READER_TYPE.key, "COALESCING")
        .set("spark.sql.files.ignoreMissingFiles", "true")
        .set("spark.sql.sources.useV1SourceList", "parquet")
        .set("spark.sql.files.maxPartitionBytes", "1g")
        .set("spark.sql.files.minPartitionNum", "1")
      val schema = StructType(Seq(
        StructField("id", LongType, nullable = true),
        StructField("p", IntegerType, nullable = true)))
      withGpuSparkSession({ spark =>
        withFailOnDataOpenFs(spark, "/p=2/", "missing") {
          val hostHandlesBefore = SpillFramework.stores.hostStore.numHandles
          val df = spark.read.schema(schema)
            .parquet(s"${FailOnDataOpenLocalFileSystem.SCHEME}://$path")
          val scans = df.queryExecution.executedPlan.collect {
            case scan: GpuFileSourceScanExec => scan
          }
          assert(scans.size == 1, "Expected one GPU Parquet scan")
          assert(scans.head.inputRDD.getNumPartitions == 1)
          scans.head.readerFactory match {
            case factory: MultiFilePartitionReaderFactoryBase =>
              assert(!factory.useMultiThread(Array(
                s"${FailOnDataOpenLocalFileSystem.SCHEME}://$path")),
                "Expected COALESCING reader for ignoreMissingFiles=true")
            case other => fail(s"Expected MultiFilePartitionReaderFactoryBase, got $other")
          }
          val rows = df.collect().map(r => (r.getLong(0), r.getInt(1))).toSet
          val expected = ((10L until 5010L).map(i => (i, 1)) ++ Seq((30L, 3), (31L, 3))).toSet
          assert(rows === expected)
          assert(FailOnDataOpenLocalFileSystem.openCounts.entrySet().stream()
            .anyMatch(e => e.getKey.contains("/p=1/") && e.getValue.get() == 2))
          assert(FailOnDataOpenLocalFileSystem.openCounts.entrySet().stream()
            .anyMatch(e => e.getKey.contains("/p=2/") && e.getValue.get() == 2),
            "Expected p=2 to succeed footer open and fail on open #2 (data copy)")
          assert(FailOnDataOpenLocalFileSystem.openCounts.entrySet().stream()
            .anyMatch(e => e.getKey.contains("/p=3/") && e.getValue.get() == 2))
          assert(SpillFramework.stores.hostStore.numHandles == hostHandlesBefore)
        }
      }, conf)
    }
  }

  test("coalescing Parquet reader handles all files in a chunk missing on data read") {
    withTempPath { dir =>
      val path = dir.getCanonicalPath
      withCpuSparkSession { spark =>
        spark.range(10, 1010, 1, 1).write.parquet(s"$path/p=1")
        spark.range(20, 22, 1, 1).write.parquet(s"$path/p=2")
      }
      val conf = new SparkConf()
        .set(RapidsConf.PARQUET_READER_TYPE.key, "COALESCING")
        .set("spark.sql.files.ignoreMissingFiles", "true")
        .set("spark.sql.sources.useV1SourceList", "parquet")
        .set("spark.sql.files.maxPartitionBytes", "1g")
        .set("spark.sql.files.minPartitionNum", "1")
      val schema = StructType(Seq(
        StructField("id", LongType, nullable = true),
        StructField("p", IntegerType, nullable = true)))
      withGpuSparkSession({ spark =>
        withFailOnDataOpenFs(spark, "/p=1/,/p=2/", "missing") {
          val hostHandlesBefore = SpillFramework.stores.hostStore.numHandles
          val df = spark.read.schema(schema)
            .parquet(s"${FailOnDataOpenLocalFileSystem.SCHEME}://$path")
          val scans = df.queryExecution.executedPlan.collect {
            case scan: GpuFileSourceScanExec => scan
          }
          assert(scans.size == 1, "Expected one GPU Parquet scan")
          assert(scans.head.inputRDD.getNumPartitions == 1)
          scans.head.readerFactory match {
            case factory: MultiFilePartitionReaderFactoryBase =>
              assert(!factory.useMultiThread(Array(
                s"${FailOnDataOpenLocalFileSystem.SCHEME}://$path")),
                "Expected COALESCING reader for ignoreMissingFiles=true")
            case other => fail(s"Expected MultiFilePartitionReaderFactoryBase, got $other")
          }
          assert(df.collect().isEmpty)
          assert(FailOnDataOpenLocalFileSystem.openCounts.entrySet().stream()
            .anyMatch(e => e.getKey.contains("/p=1/") && e.getValue.get() == 2))
          assert(FailOnDataOpenLocalFileSystem.openCounts.entrySet().stream()
            .anyMatch(e => e.getKey.contains("/p=2/") && e.getValue.get() == 2))
          assert(SpillFramework.stores.hostStore.numHandles == hostHandlesBefore)
        }
      }, conf)
    }
  }

  test("multithreaded Parquet reader aligns partition values when a file fails under " +
      "ignoreCorruptFiles") {
    withTempPath { dir =>
      val path = dir.getCanonicalPath
      withCpuSparkSession { spark =>
        spark.range(10, 1010, 1, 1).write.parquet(s"$path/p=1")
        spark.range(20, 22, 1, 1).write.parquet(s"$path/p=2")
        spark.range(30, 32, 1, 1).write.parquet(s"$path/p=3")
      }
      val conf = new SparkConf()
        .set(RapidsConf.PARQUET_READER_TYPE.key, "COALESCING")
        .set("spark.sql.files.ignoreCorruptFiles", "true")
        .set("spark.sql.sources.useV1SourceList", "parquet")
        .set("spark.sql.files.maxPartitionBytes", "1g")
        .set("spark.sql.files.minPartitionNum", "1")
      val schema = StructType(Seq(
        StructField("id", LongType, nullable = true),
        StructField("p", IntegerType, nullable = true)))
      withGpuSparkSession({ spark =>
        withFailOnDataOpenFs(spark, "/p=1/", "corrupt") {
          val hostHandlesBefore = SpillFramework.stores.hostStore.numHandles
          val df = spark.read.schema(schema)
            .parquet(s"${FailOnDataOpenLocalFileSystem.SCHEME}://$path")
          val scans = df.queryExecution.executedPlan.collect {
            case scan: GpuFileSourceScanExec => scan
          }
          assert(scans.size == 1, "Expected one GPU Parquet scan")
          assert(scans.head.inputRDD.getNumPartitions == 1)
          scans.head.readerFactory match {
            case factory: MultiFilePartitionReaderFactoryBase =>
              // ignoreCorruptFiles=true disables COALESCING and falls back to MULTITHREADED.
              assert(factory.useMultiThread(Array(
                s"${FailOnDataOpenLocalFileSystem.SCHEME}://$path")),
                "Expected MULTITHREADED fallback for ignoreCorruptFiles=true")
            case other => fail(s"Expected MultiFilePartitionReaderFactoryBase, got $other")
          }
          val rows = df.collect().map(r => (r.getLong(0), r.getInt(1))).toSet
          assert(rows === Set((20L, 2), (21L, 2), (30L, 3), (31L, 3)))
          assert(FailOnDataOpenLocalFileSystem.openCounts.entrySet().stream()
            .anyMatch(e => e.getKey.contains("/p=1/") && e.getValue.get() == 2))
          assert(SpillFramework.stores.hostStore.numHandles == hostHandlesBefore)
        }
      }, conf)
    }
  }

  test("multithreaded Parquet reader combines surviving files and aligns partition values when " +
      "a file disappears on data read") {
    withTempPath { dir =>
      val path = dir.getCanonicalPath
      withCpuSparkSession { spark =>
        // Size files strictly descending (p=1 > p=2 > p=3) so Spark packs [p=1, p=2, p=3] in
        // order inside a single FilePartition.
        spark.range(10, 5010, 1, 1).write.parquet(s"$path/p=1")
        spark.range(20, 1020, 1, 1).write.parquet(s"$path/p=2")
        spark.range(30, 32, 1, 1).write.parquet(s"$path/p=3")
      }
      def parquetSize(subDir: String): Long = {
        new java.io.File(s"$path/$subDir").listFiles()
          .filter(_.getName.endsWith(".parquet"))
          .map(_.length())
          .sum
      }
      assert(parquetSize("p=1") > parquetSize("p=2") && parquetSize("p=2") > parquetSize("p=3"))

      val conf = new SparkConf()
        .set(RapidsConf.PARQUET_READER_TYPE.key, "MULTITHREADED")
        .set(RapidsConf.READER_MULTITHREADED_COMBINE_THRESHOLD.key, "64m")
        .set(RapidsConf.READER_MULTITHREADED_COMBINE_WAIT_TIME.key, "1000")
        .set(RapidsConf.READER_MULTITHREADED_READ_KEEP_ORDER.key, "true")
        .set("spark.sql.files.ignoreMissingFiles", "true")
        .set("spark.sql.sources.useV1SourceList", "parquet")
        .set("spark.sql.files.maxPartitionBytes", "1g")
        .set("spark.sql.files.minPartitionNum", "1")
      val schema = StructType(Seq(
        StructField("id", LongType, nullable = true),
        StructField("p", IntegerType, nullable = true)))
      val cases = Seq(
        "/p=1/" -> ((20L until 1020L).map(i => (i, 2)) ++ Seq((30L, 3), (31L, 3))).toSet,
        "/p=2/" -> ((10L until 5010L).map(i => (i, 1)) ++ Seq((30L, 3), (31L, 3))).toSet)
      withGpuSparkSession({ spark =>
        cases.foreach { case (missingPath, expected) =>
          withFailOnDataOpenFs(spark, missingPath, "missing") {
            val hostHandlesBefore = SpillFramework.stores.hostStore.numHandles
            val df = spark.read.schema(schema)
              .parquet(s"${FailOnDataOpenLocalFileSystem.SCHEME}://$path")
            val scans = df.queryExecution.executedPlan.collect {
              case scan: GpuFileSourceScanExec => scan
            }
            assert(scans.size == 1, s"Expected one GPU Parquet scan for $missingPath")
            assert(scans.head.inputRDD.getNumPartitions == 1)
            scans.head.readerFactory match {
              case factory: MultiFilePartitionReaderFactoryBase =>
                assert(factory.useMultiThread(Array(
                  s"${FailOnDataOpenLocalFileSystem.SCHEME}://$path")),
                  s"Expected MULTITHREADED reader for $missingPath")
              case other => fail(s"Expected MultiFilePartitionReaderFactoryBase, got $other")
            }
            val rows = df.collect().map(r => (r.getLong(0), r.getInt(1))).toSet
            assert(rows === expected, s"Partition value mismatch when $missingPath disappears")
            // Two surviving files must be combined into one decoded batch (without combine,
            // numOutputBatches would be 2).
            assert(scans.head.metrics(GpuMetric.NUM_OUTPUT_BATCHES).value == 1,
              s"Expected surviving files to combine into 1 batch when $missingPath disappears")
            Seq("/p=1/", "/p=2/", "/p=3/").foreach { partPath =>
              assert(FailOnDataOpenLocalFileSystem.openCounts.entrySet().stream()
                .anyMatch(e => e.getKey.contains(partPath) && e.getValue.get() == 2),
                s"Expected $partPath to open twice (footer + data) when $missingPath disappears")
            }
            assert(SpillFramework.stores.hostStore.numHandles == hostHandlesBefore)
          }
        }
      }, conf)
    }
  }

  test("Parquet readers split batches when only one datetime rebase mode differs") {
    val cases = Seq(
      ("int96_legacy_vs_corrected", "LEGACY", "CORRECTED", "CORRECTED", "CORRECTED"),
      ("int96_corrected_vs_legacy", "CORRECTED", "CORRECTED", "LEGACY", "CORRECTED"),
      ("date_corrected_vs_legacy", "CORRECTED", "CORRECTED", "CORRECTED", "LEGACY"))
    withTempPath { dir =>
      val basePath = dir.getCanonicalPath
      val writeConf = new SparkConf()
        .set("spark.sql.session.timeZone", "UTC")
        .set("spark.sql.parquet.outputTimestampType", "INT96")
      withCpuSparkSession({ spark =>
        cases.foreach { case (name, firstInt96, firstDate, secondInt96, secondDate) =>
          val tablePath = s"$basePath/$name"
          spark.conf.set("spark.sql.parquet.int96RebaseModeInWrite", firstInt96)
          spark.conf.set("spark.sql.parquet.datetimeRebaseModeInWrite", firstDate)
          spark.range(0, 1000, 1, 1)
            .selectExpr("id", "'first' as src", "date'1000-01-01' as d",
              "timestamp'1000-01-01 00:00:00' as ts")
            .write.mode("overwrite").parquet(tablePath)
          spark.conf.set("spark.sql.parquet.int96RebaseModeInWrite", secondInt96)
          spark.conf.set("spark.sql.parquet.datetimeRebaseModeInWrite", secondDate)
          spark.range(0, 10, 1, 1)
            .selectExpr("id", "'second' as src", "date'1000-01-01' as d",
              "timestamp'1000-01-01 00:00:00' as ts")
            .write.mode("append").parquet(tablePath)
        }
      }, writeConf)

      def readCounts(spark: org.apache.spark.sql.SparkSession,
          tablePath: String): Map[(String, String, String), Int] = {
        spark.read.parquet(tablePath).select("src", "d", "ts").collect()
          .groupBy(r => (r.getString(0), r.getDate(1).toString, r.getTimestamp(2).toString))
          .map { case (k, v) => k -> v.length }
      }

      val readBaseConf = new SparkConf()
        .set("spark.sql.session.timeZone", "UTC")
        .set("spark.sql.sources.useV1SourceList", "parquet")
        .set("spark.sql.files.maxPartitionBytes", "1g")
        .set("spark.sql.files.minPartitionNum", "1")
      val expectedByCase = withCpuSparkSession({ spark =>
        cases.map { case (name, _, _, _, _) =>
          name -> readCounts(spark, s"$basePath/$name")
        }.toMap
      }, readBaseConf)

      Seq("COALESCING", "MULTITHREADED").foreach { readerType =>
        val gpuConf = readBaseConf.clone()
          .set(RapidsConf.PARQUET_READER_TYPE.key, readerType)
          .set(RapidsConf.READER_MULTITHREADED_COMBINE_THRESHOLD.key, "64m")
          .set(RapidsConf.READER_MULTITHREADED_READ_KEEP_ORDER.key, "true")
        withGpuSparkSession({ spark =>
          cases.foreach { case (name, _, _, _, _) =>
            val tablePath = s"$basePath/$name"
            val df = spark.read.parquet(tablePath).select("src", "d", "ts")
            val scans = df.queryExecution.executedPlan.collect {
              case scan: GpuFileSourceScanExec => scan
            }
            assert(scans.size == 1, s"Expected one GPU Parquet scan for $readerType/$name")
            assert(scans.head.inputRDD.getNumPartitions == 1)
            val actual = df.collect()
              .groupBy(r => (r.getString(0), r.getDate(1).toString, r.getTimestamp(2).toString))
              .map { case (k, v) => k -> v.length }
            assert(actual === expectedByCase(name),
              s"Mismatch for reader=$readerType case=$name")
          }
        }, gpuConf)
      }
    }
  }

  test("coalescing Parquet reader splits mixed date rebase modes when first file disappears on " +
      "data read") {
    withTempPath { dir =>
      val path = dir.getCanonicalPath
      val writeConf = new SparkConf()
        .set("spark.sql.session.timeZone", "UTC")
        .set("spark.sql.parquet.outputTimestampType", "INT96")
        .set("spark.sql.parquet.int96RebaseModeInWrite", "CORRECTED")
      withCpuSparkSession({ spark =>
        // Size files strictly descending (p=1 > p=2 > p=3) so Spark orders them A, B, C in
        // a single FilePartition: A (LEGACY date, disappears on open #2), B (CORRECTED date
        // in year 2000), C (LEGACY date 1500-01-01).
        spark.conf.set("spark.sql.parquet.datetimeRebaseModeInWrite", "LEGACY")
        spark.range(0, 5000, 1, 1)
          .selectExpr("id", "date'1500-01-01' as d", "timestamp'2000-01-01 00:00:00' as ts")
          .write.parquet(s"$path/p=1")
        spark.conf.set("spark.sql.parquet.datetimeRebaseModeInWrite", "CORRECTED")
        spark.range(10000, 11000, 1, 1)
          .selectExpr("id", "date'2000-01-01' as d", "timestamp'2000-01-01 00:00:00' as ts")
          .write.parquet(s"$path/p=2")
        spark.conf.set("spark.sql.parquet.datetimeRebaseModeInWrite", "LEGACY")
        spark.range(20000, 20001, 1, 1)
          .selectExpr("id", "date'1500-01-01' as d", "timestamp'2000-01-01 00:00:00' as ts")
          .write.parquet(s"$path/p=3")
      }, writeConf)
      def parquetSize(subDir: String): Long = {
        new java.io.File(s"$path/$subDir").listFiles()
          .filter(_.getName.endsWith(".parquet"))
          .map(_.length())
          .sum
      }
      assert(parquetSize("p=1") > parquetSize("p=2") && parquetSize("p=2") > parquetSize("p=3"))

      val conf = new SparkConf()
        .set("spark.sql.session.timeZone", "UTC")
        .set(RapidsConf.PARQUET_READER_TYPE.key, "COALESCING")
        .set("spark.sql.files.ignoreMissingFiles", "true")
        .set("spark.sql.sources.useV1SourceList", "parquet")
        .set("spark.sql.files.maxPartitionBytes", "1g")
        .set("spark.sql.files.minPartitionNum", "1")
      val schema = StructType(Seq(
        StructField("id", LongType, nullable = true),
        StructField("d", DateType, nullable = true),
        StructField("ts", TimestampType, nullable = true),
        StructField("p", IntegerType, nullable = true)))
      withGpuSparkSession({ spark =>
        withFailOnDataOpenFs(spark, "/p=1/", "missing") {
          val hostHandlesBefore = SpillFramework.stores.hostStore.numHandles
          val df = spark.read.schema(schema)
            .parquet(s"${FailOnDataOpenLocalFileSystem.SCHEME}://$path")
            .select("id", "d", "ts")
          val scans = df.queryExecution.executedPlan.collect {
            case scan: GpuFileSourceScanExec => scan
          }
          assert(scans.size == 1, "Expected one GPU Parquet scan")
          assert(scans.head.inputRDD.getNumPartitions == 1)
          scans.head.readerFactory match {
            case factory: MultiFilePartitionReaderFactoryBase =>
              assert(!factory.useMultiThread(Array(
                s"${FailOnDataOpenLocalFileSystem.SCHEME}://$path")),
                "Expected COALESCING reader for ignoreMissingFiles=true")
            case other => fail(s"Expected MultiFilePartitionReaderFactoryBase, got $other")
          }
          val rows = df.collect()
            .map(r => (r.getLong(0), r.getDate(1).toString, r.getTimestamp(2).toString))
            .toSet
          val expected = ((10000L until 11000L).map(i =>
            (i, "2000-01-01", "2000-01-01 00:00:00.0")) ++
            Seq((20000L, "1500-01-01", "2000-01-01 00:00:00.0"))).toSet
          assert(rows === expected)
          assert(FailOnDataOpenLocalFileSystem.openCounts.entrySet().stream()
            .anyMatch(e => e.getKey.contains("/p=1/") && e.getValue.get() == 2),
            "Expected p=1 to succeed footer open and fail on open #2 (data copy)")
          assert(FailOnDataOpenLocalFileSystem.openCounts.entrySet().stream()
            .anyMatch(e => e.getKey.contains("/p=2/") && e.getValue.get() == 2))
          assert(FailOnDataOpenLocalFileSystem.openCounts.entrySet().stream()
            .anyMatch(e => e.getKey.contains("/p=3/") && e.getValue.get() == 2))
          assert(SpillFramework.stores.hostStore.numHandles == hostHandlesBefore)
        }
      }, conf)
    }
  }
}
