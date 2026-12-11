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

import java.io.File
import java.nio.charset.StandardCharsets
import java.nio.file.Files

import org.apache.spark.SparkConf
import org.apache.spark.sql.catalyst.csv.{CSVOptions => SparkCSVOptions}
import org.apache.spark.sql.functions.{col, date_add, lit}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types.{BooleanType, DecimalType, IntegerType, StringType, StructField, StructType, TimestampType}

class CsvScanSuite extends SparkQueryCompareTestSuite {
  testSparkResultsAreEqual("Test CSV projection with whitespace delimiter between date and time",
      mixedTypesFromCsvWithHeader) {
    frame => frame.select(col("c_string"), col("c_int"), col("c_timestamp"))
  }

  testSparkResultsAreEqual("Test CSV splits with chunks", floatCsvDf,
    conf = new SparkConf()
        .set(RapidsConf.MAX_READER_BATCH_SIZE_ROWS.key, "1")
        .set(RapidsConf.ENABLE_READ_CSV_FLOATS.key, "true")) {
    frame => frame.select(col("floats"))
  }

  testSparkResultsAreEqual(
      "Test CSV count chunked by rows",
      intsFromCsv,
      conf = new SparkConf()
          .set(RapidsConf.MAX_READER_BATCH_SIZE_ROWS.key, "1")) {
    frameCount
  }

  testSparkResultsAreEqual(
      "Test CSV count chunked by bytes",
      intsFromCsv,
      conf = new SparkConf()
          .set(RapidsConf.MAX_READER_BATCH_SIZE_BYTES.key, "0")) {
    frameCount
  }

  /**
   * Running with an inferred schema results in running things that are not columnar optimized.
   */
  ALLOW_NON_GPU_testSparkResultsAreEqual("Test CSV inferred schema",
    intsFromCsvInferredSchema, Seq("FileSourceScanExec", "FilterExec", "CollectLimitExec",
      "GreaterThan", "Length", "StringTrim", "LocalTableScanExec", "DeserializeToObjectExec",
      "Invoke", "AttributeReference", "Literal"),
    conf = new SparkConf()) {
    frame => frame.select(col("*"))
  }

  testSparkResultsAreEqual(
    "Test CSV parse dates",
    datesCsvDf,
    conf=new SparkConf()) {
    df => df.withColumn("next_day", date_add(col("dates"), lit(1)))
  }

  testSparkResultsAreEqual(
    "Test CSV parse timestamps as dates",
    timestampsAsDatesCsvDf,
    conf=new SparkConf()) {
    df => df.withColumn("next_day", date_add(col("dates"), lit(1)))
  }

  testGpuReadFallback(
    "Test CSV decimal parse with non-US locale falls back",
    "FileSourceScanExec",
    (file: File) => spark => {
      spark.read
        .format("csv")
        .option("delimiter", ";")
        .option("locale", "de-DE")
        .schema(StructType(Array(StructField("amount", DecimalType(10, 2)))))
        .load(file.getCanonicalPath)
    },
    (_, file) => {
      Files.createDirectories(file.toPath)
      Files.write(file.toPath.resolve("part-00000.csv"),
        "1.234,56\n".getBytes(StandardCharsets.UTF_8))
    },
    execsAllowedNonGpu = Seq("FileSourceScanExec", "ShuffleExchangeExec")) {
    df => df.select(col("amount"))
  }

  for ((optName, optVal) <- Seq(
    ("ignoreLeadingWhiteSpace", "true"),
    ("ignoreTrailingWhiteSpace", "true"),
    ("multiLine", "true"),
    ("unescapedQuoteHandling", "STOP_AT_CLOSING_QUOTE"))) {
    testGpuReadFallback(
      s"Test CSV read with $optName=$optVal falls back",
      "FileSourceScanExec",
      (file: File) => spark => {
        spark.read
          .format("csv")
          .option(optName, optVal)
          .schema(StructType(Array(
            StructField("id", IntegerType),
            StructField("s", StringType),
            StructField("b", BooleanType),
            StructField("d", DecimalType(10, 2)))))
          .load(file.getCanonicalPath)
      },
      (_, file) => {
        Files.createDirectories(file.toPath)
        val content = if (optName == "multiLine") {
          "1,\"line1\r\nline2\",true,1.50\n"
        } else if (optName == "unescapedQuoteHandling") {
          "1,\"a,\"\"b,c\",true,1.50\n"
        } else {
          "1, hello , true , 1.50 \n2,\" hello \",\" true \",\" 1.50 \"\n"
        }
        Files.write(file.toPath.resolve("part-00000.csv"),
          content.getBytes(StandardCharsets.UTF_8))
      },
      conf = new SparkConf().set(RapidsConf.ENABLE_READ_CSV_DECIMALS.key, "true"),
      execsAllowedNonGpu = Seq("FileSourceScanExec", "ShuffleExchangeExec")) {
      df => df.select(col("id"), col("s"), col("b"), col("d"))
    }
  }

  test("Test CSV default boolean and decimal parsing does not strip whitespace") {
    val file = Files.createTempFile("csv-bool-dec-whitespace", ".csv")
    val content = Seq(
      "0,true,1.50",
      "1,FALSE,-0.25",
      "2, true, 1.50",
      "3,true ,1.50 ",
      "4, true , 1.50 ",
      "5,\"true\",\"1.50\"",
      "6,\" true\",\" 1.50\"",
      "7,\"true \",\"1.50 \"",
      "8,\"\ttrue\",\"\t1.50\"",
      "9,\"true\t\",\"1.50\t\"",
      "10,False,\"1,234.56\"",
      "11,True,\" 1,234.56\"",
      "12,True,\"1,234.56 \""
    ).mkString("\n") + "\n"
    Files.write(file, content.getBytes(StandardCharsets.UTF_8))
    try {
      val schema = StructType(Array(
        StructField("id", IntegerType),
        StructField("b", BooleanType),
        StructField("d", DecimalType(10, 2))))
      val conf = new SparkConf()
        .set(RapidsConf.ENABLE_READ_CSV_DECIMALS.key, "true")
      val (fromCpu, fromGpu) = runOnCpuAndGpu(
        spark => spark.read.schema(schema).csv(file.toUri.toString),
        df => df,
        conf = conf)
      compareResults(sort = false, 0.0, fromCpu, fromGpu)
    } finally {
      Files.deleteIfExists(file)
    }
  }

  // Fails with Spark 3.2.0 and later - see https://github.com/NVIDIA/spark-rapids/issues/4940
  testSparkResultsAreEqual(
    "Test CSV parse ints as timestamps ansiEnabled=false",
    intsAsTimestampsFromCsv,
    assumeCondition = _ => (!VersionUtils.isSpark320OrLater,
      "https://github.com/NVIDIA/spark-rapids/issues/4940"),
    conf=new SparkConf().set(SQLConf.ANSI_ENABLED.key, "false")) {
    df => df
  }

  // Fails with Spark 3.2.0 and later - see https://github.com/NVIDIA/spark-rapids/issues/4940
  testSparkResultsAreEqual(
    "Test CSV parse ints as timestamps ansiEnabled=true",
    intsAsTimestampsFromCsv,
    assumeCondition = _ => (!VersionUtils.isSpark320OrLater,
      "https://github.com/NVIDIA/spark-rapids/issues/4940"),
    conf=new SparkConf().set(SQLConf.ANSI_ENABLED.key, "true")) {
    df => df
  }

  private def intsAsTimestampsFromCsv = {
    fromCsvDf("ints.csv", StructType(Array(
      StructField("ints_1", TimestampType),
      StructField("ints_2", TimestampType),
      StructField("ints_3", TimestampType),
      StructField("ints_4", TimestampType)
    )))(_)
  }

  test("gpuOutputBatchBytes metric is recorded for CSV scan") {
    withGpuSparkSession({ spark =>
      val df = intsFromCsv(spark)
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

  private val bomCases = Seq(
    ("BOM only", "\uFEFF", Map.empty[String, String]),
    ("BOM and literal NUL", "\uFEFF\u0000", Map.empty[String, String]),
    ("custom line separator", "\uFEFF", Map("lineSep" -> "|")),
    ("custom null value", "\uFEFF", Map("nullValue" -> "NULL")),
    ("custom null marker", "\uFEFFNULL,tail", Map("nullValue" -> "NULL")),
    ("quote disabled", "\uFEFF", Map("quote" -> "")),
    ("quoted delimiter", "\uFEFF\"quoted,value\",tail",
      Map("lineSep" -> (if (isSpark340OrLater) "\r\n" else "\n"))))

  for ((name, record, options) <- bomCases; numColumns <- Seq(1, 2)) {
    test(s"BOM record matches the CPU CSV file reader: $name, columns=$numColumns") {
      val schema = StructType((0 until numColumns).map(i => StructField(s"c$i", StringType)))
      val readOptions = options ++ Map("header" -> "false", "comment" -> "#")
      val separator = options.getOrElse("lineSep", "\n")
      val file = Files.createTempFile("csv-bom-shim", ".csv")
      try {
        // Hadoop consumes the file BOM; the following BOM belongs to the first CSV record.
        Files.write(file, ("\uFEFF" + record + separator)
          .getBytes(StandardCharsets.UTF_8))
        withCpuSparkSession({ spark =>
          val frame = spark.read.schema(schema).options(readOptions).csv(file.toUri.toString)
          val rows = frame.collect()
          assert(rows.length == 1)
          val expected = rows.head.toSeq.map(_.asInstanceOf[String])
          val factory = new FilterCsvEmptyHostLineBuffererFactory(
            new SparkCSVOptions(readOptions, false, "UTC"), numColumns, false)
          val bytes = ("prefix" + record + "suffix").getBytes(StandardCharsets.UTF_8)
          val actual = factory.parseBomRecord(bytes, "prefix".length,
            record.getBytes(StandardCharsets.UTF_8).length).toSeq
          assert(actual == expected)
          if (record.contains('\u0000')) {
            assert(actual.head == "\u0000")
          }
        }, new SparkConf().set("spark.sql.sources.useV1SourceList", "csv")
          .set("spark.sql.files.maxPartitionBytes", "1m"))
      } finally {
        Files.deleteIfExists(file)
      }
    }
  }

}
