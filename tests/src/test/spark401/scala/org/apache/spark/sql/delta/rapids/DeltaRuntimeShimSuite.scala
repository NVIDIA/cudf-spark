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
{"spark":["401","402","411"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.delta.rapids

import java.lang.reflect.{InvocationTargetException, Modifier}
import java.util

import scala.annotation.nowarn
import scala.collection.mutable.ArrayBuffer

import com.nvidia.spark.rapids.{GpuOverrides, RapidsConf, SparkQueryCompareTestSuite}
import com.nvidia.spark.rapids.delta.{DeltaProvider, GpuStatsColumnSelection, NoDeltaProvider}
import org.scalatestplus.mockito.MockitoSugar.mock

import org.apache.spark.{SPARK_VERSION, SparkConf, SparkException}
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.{Dataset, Row, SaveMode, SparkSession}
import org.apache.spark.sql.catalyst.expressions.{AttributeReference, Literal}
import org.apache.spark.sql.catalyst.util.CaseInsensitiveMap
import org.apache.spark.sql.connector.catalog.{Identifier, TableCatalog}
import org.apache.spark.sql.connector.expressions.Transform
import org.apache.spark.sql.delta.{DeltaAnalysisException, DeltaLog, DeltaOptions,
  DeltaParquetFileFormat, NumRecordsStats}
import org.apache.spark.sql.delta.actions.{Metadata, Protocol}
import org.apache.spark.sql.delta.catalog.DeltaCatalog
import org.apache.spark.sql.delta.commands.{WriteIntoDelta, WriteIntoDeltaLike}
import org.apache.spark.sql.delta.schema.ImplicitMetadataOperation
import org.apache.spark.sql.execution.FileSourceScanExec
import org.apache.spark.sql.execution.command.LeafRunnableCommand
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.types.{DataType, IntegerType, LongType, MetadataBuilder, StructField,
  StructType, VariantType}

class DeltaRuntimeShimSuite extends SparkQueryCompareTestSuite {
  private def isDelta43: Boolean = DeltaRuntimeShim.isSupportedDelta43Version(io.delta.VERSION)

  test("Delta 4.3 test profile selects the required runtime") {
    sys.props.get("rapids.test.delta43.version") match {
      case Some(expectedVersion) =>
        assert(isDelta43,
          s"delta43-tests must run against a supported Delta 4.3 version, " +
            s"found ${io.delta.VERSION}")
        assert(io.delta.VERSION == expectedVersion)
      case None =>
        assert(!isDelta43,
          s"rapids.test.delta43.version must be set when testing Delta ${io.delta.VERSION}")
        cancel("delta43-tests profile is not active")
    }
  }

  test("delta provider resolves from the installed Delta Lake version") {
    val provider = DeltaProvider()
    assert(provider ne NoDeltaProvider)
    val expectedProvider = io.delta.VERSION match {
      case "4.0.0" | "4.0.1" => "Delta40xProvider"
      case "4.1.0" => "Delta41xProvider"
      case v if v.matches("""4\.1\.1\.\d+""") => "Delta41xProvider"
      case "4.2.0" => "Delta42xProvider"
      case _ if isDelta43 => "Delta43xProvider"
      case _ => fail(s"Unexpected Delta Lake version: ${io.delta.VERSION}")
    }
    assert(provider.getClass.getSimpleName == s"$expectedProvider$$")
  }

  test("explicit stats columns select the new logical column after a physical name collision") {
    def field(logicalName: String, physicalName: String): StructField = {
      val metadata = new MetadataBuilder()
        .putString("delta.columnMapping.physicalName", physicalName)
        .build()
      StructField(logicalName, LongType, metadata = metadata)
    }

    val schema = StructType(Seq(
      field("amount_old", "amount"),
      field("amount", "col-new")))
    val deltaMetadata = Metadata(
      schemaString = schema.json,
      configuration = Map(
        "delta.columnMapping.mode" -> "name",
        "delta.dataSkippingStatsColumns" -> "amount"))

    val selection = GpuStatsColumnSelection.fromMetadata(deltaMetadata, schema)

    assert(selection.tableDataSchema.fieldNames === Array("col-new"))
    assert(selection.numIndexedCols === -1)
  }

  test("explicit stats columns map whole nested structs in table schema order") {
    def field(
        logicalName: String,
        physicalName: String,
        dataType: DataType = LongType): StructField = {
      val metadata = new MetadataBuilder()
        .putString("delta.columnMapping.physicalName", physicalName)
        .build()
      StructField(logicalName, dataType, metadata = metadata)
    }

    val innerSchema = StructType(Seq(
      field("deepFirst", "deep-first-physical"),
      field("deepSecond", "deep-second-physical")))
    val nestedSchema = StructType(Seq(
      field("first", "first-physical"),
      field("inner", "inner-physical", innerSchema),
      field("last", "last-physical")))
    val tableSchema = StructType(Seq(
      field("before", "before-physical"),
      field("nested", "nested-physical", nestedSchema),
      field("selected", "selected-physical")))
    val deltaMetadata = Metadata(
      schemaString = tableSchema.json,
      configuration = Map(
        "delta.columnMapping.mode" -> "name",
        "delta.dataSkippingStatsColumns" -> "selected,nested"))

    val selection = GpuStatsColumnSelection.fromMetadata(deltaMetadata, tableSchema)

    assert(selection.tableDataSchema.fieldNames ===
      Array("nested-physical", "selected-physical"))
    val selectedNested = selection.tableDataSchema("nested-physical")
      .dataType.asInstanceOf[StructType]
    assert(selectedNested.fieldNames ===
      Array("first-physical", "inner-physical", "last-physical"))
    val selectedInner = selectedNested("inner-physical").dataType.asInstanceOf[StructType]
    assert(selectedInner.fieldNames === Array("deep-first-physical", "deep-second-physical"))
    assert(selection.numIndexedCols === -1)

    val parentAndChildMetadata = Metadata(
      schemaString = tableSchema.json,
      configuration = Map(
        "delta.columnMapping.mode" -> "name",
        "delta.dataSkippingStatsColumns" -> "NeStEd,nested.first"))

    val parentAndChildSelection =
      GpuStatsColumnSelection.fromMetadata(parentAndChildMetadata, tableSchema)

    assert(parentAndChildSelection.tableDataSchema.fieldNames === Array("nested-physical"))
    val selectedChild = parentAndChildSelection.tableDataSchema("nested-physical")
      .dataType.asInstanceOf[StructType]
    assert(selectedChild.fieldNames === Array("first-physical"))
    assert(parentAndChildSelection.numIndexedCols === -1)
  }

  test("stats column selection handles an empty explicit list and indexed-count fallback") {
    val tableSchema = StructType(Seq(
      StructField("first", LongType),
      StructField("second", LongType)))
    val emptyMetadata = Metadata(
      schemaString = tableSchema.json,
      configuration = Map("delta.dataSkippingStatsColumns" -> ""))

    val emptySelection = GpuStatsColumnSelection.fromMetadata(emptyMetadata, tableSchema)

    assert(emptySelection.tableDataSchema.isEmpty)
    assert(emptySelection.numIndexedCols === -1)

    val indexedColumnSchema = StructType(Seq(StructField("indexed", LongType)))
    val countMetadata = Metadata(
      schemaString = tableSchema.json,
      configuration = Map("delta.dataSkippingNumIndexedCols" -> "7"))

    val countSelection =
      GpuStatsColumnSelection.fromMetadata(countMetadata, indexedColumnSchema)

    assert(countSelection.tableDataSchema === indexedColumnSchema)
    assert(countSelection.numIndexedCols === 7)
  }

  test("explicit stats columns keep logical names when column mapping is none") {
    def field(
        logicalName: String,
        physicalName: String,
        dataType: DataType = LongType): StructField = {
      val metadata = new MetadataBuilder()
        .putString("delta.columnMapping.physicalName", physicalName)
        .build()
      StructField(logicalName, dataType, metadata = metadata)
    }

    val nestedSchema = StructType(Seq(
      field("low", "col-stale-low"),
      field("high", "col-stale-high")))
    val tableSchema = StructType(Seq(
      field("first", "col-stale-first"),
      field("a", "col-stale-a"),
      field("nested", "col-stale-nested", nestedSchema)))
    val deltaMetadata = Metadata(
      schemaString = tableSchema.json,
      configuration = Map(
        "delta.columnMapping.mode" -> "none",
        "delta.dataSkippingStatsColumns" -> "a,nested"))

    val selection = GpuStatsColumnSelection.fromMetadata(deltaMetadata, tableSchema)

    assert(selection.tableDataSchema.fieldNames === Array("a", "nested"))
    val selectedNested = selection.tableDataSchema("nested").dataType.asInstanceOf[StructType]
    assert(selectedNested.fieldNames === Array("low", "high"))
    assert(selection.numIndexedCols === -1)
  }

  test("Delta 4.2 runtime shim selection covers supported Spark versions") {
    Seq("4.0.1", "4.1.1").foreach { sparkVersion =>
      val shimClassName = DeltaRuntimeShim.getDelta42PlusShimClassName("4.2.0", sparkVersion)
      assert(shimClassName.exists(_.contains("delta42x")))
    }
  }

  test("Delta 4.2 runtime shim selection rejects unsupported combinations") {
    val unsupported = Seq(
      ("4.2.0", "4.0.0"),
      ("4.2.0", "4.0.2"),
      ("4.2.0", "4.0.3"),
      ("4.2.0", "4.0.4"),
      ("4.2.0", "4.0.5"),
      ("4.2.0", "4.1.0"),
      ("4.2.0", "4.1.2"),
      ("4.2.0", "4.1.3"),
      ("4.2.0", "4.1.4"),
      ("4.2.1", "4.0.1"))

    unsupported.foreach { case (deltaVersion, sparkVersion) =>
      assert(DeltaRuntimeShim.getDelta42PlusShimClassName(deltaVersion, sparkVersion).isEmpty)
    }
    assert(DeltaRuntimeShim.getShimClassName("4.2.1").isEmpty)
  }

  test("Delta 4.3 runtime shim selection covers supported Spark versions") {
    val supportedDelta43 = Seq("4.3.0", "4.3.1", "4.3.2.0", "4.3.2.2", "4.3.2.3", "4.3.2.10")
    for {
      sparkVersion <- Seq("4.0.1", "4.1.1")
      deltaVersion <- supportedDelta43
    } {
      val shimClassName = DeltaRuntimeShim.getDelta42PlusShimClassName(deltaVersion, sparkVersion)
      assert(shimClassName.exists(_.contains("delta43x")))
    }
    if (Seq("4.0.1", "4.1.1").contains(SPARK_VERSION)) {
      supportedDelta43.foreach { deltaVersion =>
        assert(DeltaRuntimeShim.getShimClassName(deltaVersion).exists(_.contains("delta43x")),
          deltaVersion)
      }
    }
  }

  test("Delta 4.3 runtime shim selection rejects unsupported combinations") {
    for {
      deltaVersion <- Seq("4.3.0", "4.3.1", "4.3.2.2", "4.3.2.3")
      sparkVersion <- Seq(
        "4.0.0", "4.0.2", "4.0.3", "4.0.4", "4.0.5",
        "4.1.0", "4.1.2", "4.1.3", "4.1.4")
    } {
      assert(DeltaRuntimeShim.getDelta42PlusShimClassName(
        deltaVersion, sparkVersion).isEmpty)
    }
    Seq("4.3.2", "4.3.2.", "4.3.2.x", "4.3.2.\u0663", "4.3.2.2-SNAPSHOT", "4.3.2.2.1",
      "4.3.3", "4.3.0-SNAPSHOT", "4.3.", "4.3.x", "4.3",
      "4.4.0", "4.4.1", "5.0.0").foreach { deltaVersion =>
      assert(DeltaRuntimeShim.getDelta42PlusShimClassName(deltaVersion, "4.0.1").isEmpty,
        deltaVersion)
      assert(DeltaRuntimeShim.getShimClassName(deltaVersion).isEmpty, deltaVersion)
    }
    assert(DeltaRuntimeShim.getDelta42PlusShimClassName(null, "4.0.1").isEmpty)
    assert(DeltaRuntimeShim.getSpark4PreDelta42ShimClassName(null, "4.0.1").isEmpty)
    assert(DeltaRuntimeShim.getShimClassName(null).isEmpty)
    assert(!DeltaRuntimeShim.isSupportedDelta43Version(null))
  }

  test("pre-4.2 runtime shim selection covers supported Spark lines") {
    Seq(
      ("4.0.0", "4.0.0", "delta40x"),
      ("4.0.1", "4.0.5", "delta40x"),
      ("4.1.0", "4.1.0", "delta41x"),
      ("4.1.0", "4.1.1", "delta41x"),
      ("4.1.1.0", "4.1.1", "delta41x"),
      ("4.1.1.3", "4.1.1", "delta41x"),
      ("4.1.1.10", "4.1.1", "delta41x")
    ).foreach { case (deltaVersion, sparkVersion, expectedShim) =>
      val shimClassName =
        DeltaRuntimeShim.getSpark4PreDelta42ShimClassName(deltaVersion, sparkVersion)
      assert(shimClassName.exists(_.contains(expectedShim)))
    }
  }

  test("pre-4.2 runtime shim selection rejects unsupported combinations") {
    Seq(
      ("4.1.0", "4.0.1"),
      ("4.0.1", "4.1.1"),
      ("4.1.1.3", "4.1.0"),
      ("4.1.1.3", "4.1.2"),
      ("4.1.1", "4.1.1"),
      ("4.1.1.", "4.1.1"),
      ("4.1.1.x", "4.1.1"),
      ("4.1.1.\u0663", "4.1.1"),
      ("4.1.1.3-SNAPSHOT", "4.1.1"),
      ("4.1.1.3.1", "4.1.1"),
      ("4.1.2.3", "4.1.1"),
      ("4.1.0", "4.1.2"),
      ("4.1.0", "4.1.3"),
      ("4.1.0", "4.1.4"),
      ("4.1.0", "4.2.0"),
      ("3.3.3", "4.0.1"),
      ("2.4.0", "4.1.1")
    ).foreach { case (deltaVersion, sparkVersion) =>
      assert(DeltaRuntimeShim.getSpark4PreDelta42ShimClassName(
        deltaVersion, sparkVersion).isEmpty)
    }
  }

  test("getShimClassName dispatches pre-4.2 versions on the running Spark line") {
    val (supportedDelta, expectedShim, unsupportedDelta) =
      if (org.apache.spark.SPARK_VERSION.startsWith("4.0.")) {
        ("4.0.1", "delta40x", "4.1.0")
      } else {
        assert(org.apache.spark.SPARK_VERSION.startsWith("4.1.1"))
        assert(DeltaRuntimeShim.getShimClassName("4.1.1.3").exists(_.contains("delta41x")))
        ("4.1.0", "delta41x", "4.0.1")
      }
    assert(DeltaRuntimeShim.getShimClassName(supportedDelta).exists(_.contains(expectedShim)))
    assert(DeltaRuntimeShim.getShimClassName(unsupportedDelta).isEmpty)
    assert(DeltaRuntimeShim.getShimClassName("4.1.1").isEmpty)
  }

  test("Delta 3.3 runtime shim selection requires Delta 3.3") {
    Seq("3.3.0", "3.3.3").foreach { deltaVersion =>
      assert(DeltaRuntimeShim.getDelta33ShimClassName(deltaVersion).exists(_.contains("delta33x")))
    }
    Seq("3.2.1", "3.1.0", "4.0.0").foreach { deltaVersion =>
      assert(DeltaRuntimeShim.getDelta33ShimClassName(deltaVersion).isEmpty)
    }
    assert(DeltaRuntimeShim.getDelta33ShimClassName(null).isEmpty)
  }

  test("claimed DeltaParquetFileFormat scan runs on GPU") {
    withGpuSparkSession { spark =>
      withTempPath { tablePath =>
        val path = tablePath.getCanonicalPath
        spark.range(0, 5).toDF("id").write.parquet(path)
        val parquetScan = spark.read.parquet(path).queryExecution.sparkPlan.collectFirst {
          case s: FileSourceScanExec => s
        }.getOrElse(fail("Expected FileSourceScanExec"))
        val deltaFormat = DeltaParquetFileFormat(Protocol(), Metadata())
        val deltaScan = parquetScan.copy(
          relation = parquetScan.relation.copy(fileFormat = deltaFormat)(spark))
        val planned = GpuOverrides(spark).apply(deltaScan)
        assert(planned.isInstanceOf[GpuFileSourceScanExec])
      }
    }
  }

  test("GPU write factory has no default implementation") {
    val method = classOf[DeltaRuntimeShim].getMethod(
      "createGpuWrite", classOf[GpuDeltaLog], classOf[WriteIntoDelta])
    assert(Modifier.isAbstract(method.getModifiers))
  }

  test("Delta 4.2 and 4.3 GPU writes use the runtime-specific GPU implementation") {
    assume(io.delta.VERSION == "4.2.0" || isDelta43)
    val deltaLog = mock[DeltaLog]
    val cpuWrite = WriteIntoDelta(
      deltaLog,
      SaveMode.Append,
      new DeltaOptions(Map.empty[String, String], new SQLConf),
      partitionColumns = Nil,
      configuration = Map.empty,
      data = mock[Dataset[Row]])
    val gpuWrite = DeltaRuntimeShim.createGpuWrite(
      new GpuDeltaLog(deltaLog, new RapidsConf(Map.empty[String, String])), cpuWrite)

    val expectedClass = io.delta.VERSION match {
      case "4.2.0" => "GpuWriteIntoDelta42x"
      case _ if isDelta43 => "GpuWriteIntoDelta43x"
      case version => fail(s"Unexpected Delta Lake version: $version")
    }
    assert(gpuWrite.getClass.getSimpleName == expectedClass)
    assert(gpuWrite.isInstanceOf[GpuWriteIntoDeltaBase])
    assert(gpuWrite.isInstanceOf[LeafRunnableCommand])
    assert(gpuWrite.isInstanceOf[ImplicitMetadataOperation])
    assert(gpuWrite.withNewWriterConfiguration(Map("key" -> "value"))
      .getClass.getSimpleName == expectedClass)

    val accessor = classOf[WriteIntoDeltaLike]
      .getMethod("ReplaceWhereExprsAndDataFilterPresenceInExprs")
    assert(accessor.invoke(gpuWrite) != null)
  }

  test("Delta 4.3 schema overwrite eligibility matches the upstream writer") {
    assume(isDelta43)
    withCpuSparkSession { spark =>
      val deltaLog = mock[DeltaLog]
      Seq(Map.empty[String, String], Map("replaceWhere" -> "id = 1"),
        Map("replaceOn" -> "target.id = source.id"), Map("replaceUsing" -> "id")).foreach {
        options =>
          val cpuWrite = WriteIntoDelta(deltaLog, SaveMode.Overwrite,
            new DeltaOptions(options + ("overwriteSchema" -> "true"), new SQLConf),
            Nil, Map.empty, spark.range(3).toDF())
          val gpuWrite = DeltaRuntimeShim.createGpuWrite(
            new GpuDeltaLog(deltaLog, new RapidsConf(Map.empty[String, String])), cpuWrite)
          val expected = cpuWrite.getClass.getMethod("canOverwriteSchema").invoke(cpuWrite)
          assert(gpuWrite.getClass.getMethod("canOverwriteSchema").invoke(gpuWrite) == expected)
      }
    }
  }

  test("Delta 4.3 uses Spark 4.1's V1 saveAsTable marker") {
    assume(isDelta43 && org.apache.spark.SPARK_VERSION.startsWith("4.1."))
    val v1Options = new DeltaOptions(
      Map("__v1_save_as_table_overwrite" -> "true"), new SQLConf)
    assert(DeltaRuntimeShim.isV1WriterSaveAsTableOverwrite(v1Options, SaveMode.Overwrite))
    assert(!DeltaRuntimeShim.isV1WriterSaveAsTableOverwrite(v1Options, SaveMode.Append))
    val v2Options = new DeltaOptions(Map.empty[String, String], new SQLConf)
    assert(!DeltaRuntimeShim.isV1WriterSaveAsTableOverwrite(v2Options, SaveMode.Overwrite))
  }

  test("Delta 4.3 prepared replacement copies retain GPU dispatch and prepared fields") {
    assume(isDelta43)
    withCpuSparkSession { spark =>
      val deltaLog = mock[DeltaLog]
      val gpuDeltaLog = new GpuDeltaLog(deltaLog, new RapidsConf(Map.empty[String, String]))
      val originalData = spark.range(3).toDF()
      val cpuWrite = WriteIntoDelta(deltaLog, SaveMode.Overwrite,
        new DeltaOptions(Map("replaceUsing" -> "id"), spark.sessionState.conf),
        Nil, Map.empty, originalData)
      // Reflection keeps this suite compilable against older Delta runtimes sharing these shims.
      val adapterClass = Class.forName(
        "org.apache.spark.sql.delta.rapids.delta43x.GpuPreparedReplaceWrite43x")
      val prepared = adapterClass.getConstructors.head.newInstance(gpuDeltaLog, cpuWrite)
        .asInstanceOf[WriteIntoDelta]
      val materializedData = spark.range(2, 5).toDF()
      val preparedOptions = new DeltaOptions(Map(
        "replaceUsing" -> "id", "targetAlias" -> "__replace_using_table_alias__"),
        spark.sessionState.conf)
      val copyMethod = adapterClass.getMethods.find(m =>
        m.getName == "copy" && m.getParameterCount == 9).get
      val copied = copyMethod.invoke(prepared, deltaLog, SaveMode.Overwrite, preparedOptions,
        Nil, Map("prepared" -> "true"), materializedData, None, None, Boolean.box(true))
        .asInstanceOf[WriteIntoDelta]
      assert(copied.getClass == adapterClass)
      assert(copied.data eq materializedData)
      assert(copied.options eq preparedOptions)
      assert(copied.configuration == Map("prepared" -> "true"))
      assert(adapterClass.getMethod("copy$default$9").invoke(copied) == Boolean.box(true))
      val configured = copied.withNewWriterConfiguration(Map("updated" -> "true"))
      assert(configured.getClass == adapterClass)
      assert(configured.data eq materializedData)
      assert(configured.configuration == Map("updated" -> "true"))
    }
  }

  test("Delta 4.3 writer feature flags apply to plain and V1 factories") {
    assume(isDelta43)
    Seq("replaceOn", "replaceUsing").foreach { option =>
      val conf = new SparkConf().set(
        s"spark.databricks.delta.$option.dataframe.writer.enabled", "false")
      withCpuSparkSession({ spark =>
        withTempPath { tablePath =>
          val deltaLog = DeltaLog.forTable(spark, tablePath.getAbsolutePath)
          val gpuLog = new GpuDeltaLog(deltaLog, new RapidsConf(Map.empty[String, String]))
          val value = if (option == "replaceOn") "true" else "id"
          for (mode <- Seq(SaveMode.Append, SaveMode.Overwrite);
               origin <- Seq(None, Some(DeltaWriteOrigin.V1Save),
                 Some(DeltaWriteOrigin.V1SaveAsTable))) {
            val cpuWrite = WriteIntoDelta(deltaLog, mode,
              new DeltaOptions(Map(option -> value), spark.sessionState.conf),
              Nil, Map.empty, spark.range(3).toDF())
            val error = intercept[DeltaAnalysisException] {
              origin match {
                case Some(api) => DeltaRuntimeShim.createGpuWrite(gpuLog, cpuWrite, api)
                case None => DeltaRuntimeShim.createGpuWrite(gpuLog, cpuWrite)
              }
            }
            assert(error.getMessage.contains("DELTA_OPERATION_NOT_ALLOWED"))
          }
        }
      }, conf)
    }
  }

  test("Delta 4.3 replacement factory retains upstream command and by-name preparation") {
    assume(isDelta43)
    withCpuSparkSession { spark =>
      withTempPath { tablePath =>
        val deltaLog = DeltaLog.forTable(spark, tablePath.getAbsolutePath)
        val cpuWrite = WriteIntoDelta(deltaLog, SaveMode.Overwrite,
          new DeltaOptions(Map("replaceUsing" -> "id"), spark.sessionState.conf),
          Nil, Map.empty, spark.range(3).toDF())
        val gpuWrite = DeltaRuntimeShim.createGpuWrite(
          new GpuDeltaLog(deltaLog, new RapidsConf(Map.empty[String, String])), cpuWrite,
          DeltaWriteOrigin.V1Save)
        for (mode <- Seq(SaveMode.Append, SaveMode.Overwrite);
             options <- Seq(Map("replaceOn" -> "true"), Map("replaceUsing" -> "id"))) {
          val plainCpuWrite = cpuWrite.copy(mode = mode,
            options = new DeltaOptions(options, spark.sessionState.conf))
          val plainWrite = DeltaRuntimeShim.createGpuWrite(
            new GpuDeltaLog(deltaLog, new RapidsConf(Map.empty[String, String])), plainCpuWrite)
          assert(plainWrite.getClass.getSimpleName == "GpuWriteIntoDelta43x")
        }
        assert(gpuWrite.getClass.getSimpleName == "GpuInsertReplaceOnOrUsingCommand")
        val cpuCommand = gpuWrite.getClass.getMethod("cpuCommand").invoke(gpuWrite)
        assert(cpuCommand.getClass.getSimpleName == "DeltaInsertReplaceOnOrUsingCommand")
        assert(cpuCommand.getClass.getMethod("byName").invoke(cpuCommand) == Boolean.box(true))
        val configured = gpuWrite.withNewWriterConfiguration(Map("updated" -> "true"))
        assert(configured.configuration == Map("updated" -> "true"))
        assert(configured.data eq cpuWrite.data)
        val rules = DeltaProvider().getRunnableCommandRules
        assert(rules.keys.exists(_.getSimpleName == "DeltaInsertReplaceOnOrUsingCommand"))
      }
    }
  }

  Seq("retry", "exhausted", "fatal").foreach { outcome =>
    test(s"Delta 4.3 replacement materialization cleanup on $outcome") {
      assume(isDelta43)
      val conf = new SparkConf()
        .set("spark.databricks.delta.insertReplaceOnOrUsing.materializeSource", "all")
      withCpuSparkSession({ spark =>
        withTempPath { tablePath =>
          val deltaLog = DeltaLog.forTable(spark, tablePath.getAbsolutePath)
          val data = spark.range(3).selectExpr("id", "id * 10 AS unused")
          val cpuWrite = WriteIntoDelta(deltaLog, SaveMode.Overwrite,
            new DeltaOptions(Map("replaceUsing" -> "id"), spark.sessionState.conf),
            Nil, Map.empty, data)
          val gpuWrite = DeltaRuntimeShim.createGpuWrite(
            new GpuDeltaLog(deltaLog, new RapidsConf(Map.empty[String, String])), cpuWrite,
            DeltaWriteOrigin.V1Save)
          val adapt = gpuWrite.getClass.getDeclaredMethod("adaptedCommand")
          adapt.setAccessible(true)
          val command = adapt.invoke(gpuWrite)
          val materializedRDD = command.getClass.getMethod("materializedSourceRDD")
          val execute = command.getClass.getDeclaredMethods
            .find(_.getName == "withMaterializeRetryAndStats").get
          execute.setAccessible(true)
          val maxAttempts = spark.conf.get(
            "spark.databricks.delta.merge.materializeSource.maxAttempts", "4").toInt
          val sources = ArrayBuffer.empty[RDD[_]]
          val fatal = new IllegalStateException("non-retryable replacement failure")
          val callback: WriteIntoDelta => String = prepared => {
            // The adapter must survive each upstream prepareWriteCmd copy, and materialization
            // must retain columns that are not referenced by the matching condition.
            assert(prepared.getClass.getSimpleName == "GpuPreparedReplaceWrite43x")
            assert(prepared.data.columns.toSeq == Seq("id", "unused"))
            assert(sources.forall(_.getStorageLevel == org.apache.spark.storage.StorageLevel.NONE))
            val rdd = materializedRDD.invoke(command).asInstanceOf[Option[RDD[_]]].get
            sources += rdd
            if (outcome == "fatal") {
              throw fatal
            } else if (sources.size == 1 || outcome == "exhausted") {
              throw new SparkException("CHECKPOINT_RDD_BLOCK_ID_NOT_FOUND",
                Map("rddBlockId" -> s"rdd_${rdd.id}_0"), null)
            }
            "done"
          }
          if (outcome == "retry") {
            assert(execute.invoke(command, spark, callback) == "done")
            assert(sources.size == 2)
          } else {
            val error = intercept[InvocationTargetException] {
              execute.invoke(command, spark, callback)
            }.getCause
            if (outcome == "fatal") {
              assert(error eq fatal)
              assert(sources.size == 1)
            } else {
              assert(error.getMessage.contains("DELTA_MERGE_MATERIALIZE_SOURCE_FAILED_REPEATEDLY"))
              assert(sources.size == maxAttempts)
            }
          }
          assert(materializedRDD.invoke(command) == None)
          assert(sources.forall(_.getStorageLevel == org.apache.spark.storage.StorageLevel.NONE))
        }
      }, conf)
    }
  }

  test("Delta 4.3 atomic and partial overwrite classification remains distinct") {
    assume(isDelta43)
    Seq(
      (Map("replaceWhere" -> "id = 1"), true, true),
      (Map("replaceOn" -> "target.id = source.id"), true, true),
      (Map("replaceUsing" -> "id"), true, true),
      (Map("partitionOverwriteMode" -> "dynamic"), false, true),
      (Map("partitionOverwriteMode" -> "static"), false, false)
    ).foreach { case (options, atomic, partial) =>
      val deltaOptions = new DeltaOptions(options, new SQLConf)
      assert(deltaOptions.getClass.getMethod("isInsertAtomicReplaceOp")
        .invoke(deltaOptions) == Boolean.box(atomic))
      assert(deltaOptions.getClass.getMethod("isInsertPartialOverwriteOp")
        .invoke(deltaOptions) == Boolean.box(partial))
    }
  }

  test("Delta 4.3 DELETE and UPDATE validate mismatched record counts") {
    assume(isDelta43)
    val deltaLog = mock[DeltaLog]
    val mismatchStats = NumRecordsStats(
      numLogicalRecordsAddedPartial = 2L,
      numLogicalRecordsRemovedPartial = 1L,
      numDeletionVectorRecordsAdded = 0L,
      numDeletionVectorRecordsRemoved = 0L,
      numFilesAddedWithoutNumRecords = 0L,
      numFilesRemovedWithoutNumRecords = 0L,
      numLogicalRecordsAddedInFilesWithDeletionVectorsPartial = 2L)

    def assertValidation(spark: org.apache.spark.sql.SparkSession): Unit = {
      spark.conf.set("spark.databricks.delta.numRecordsValidation.enabled", "true")
      Seq(
        () => DeltaRuntimeShim33x.validateDeleteNumRecords(spark, deltaLog, mismatchStats),
        () => DeltaRuntimeShim33x.validateUpdateNumRecords(spark, deltaLog, mismatchStats)
      ).foreach { validate =>
        val error = intercept[Exception](validate())
        assert(error.getMessage.contains("DELTA_NUM_RECORDS_MISMATCH"))
      }
    }

    withCpuSparkSession(assertValidation)
    withGpuSparkSession(assertValidation)
  }

  test("Delta 4.3 GPU transactions use the 4.3 writer behavior") {
    assume(isDelta43)
    val parquetOutputTimestampType = "spark.sql.parquet.outputTimestampType"
    val parquetWriterVersion = "parquet.writer.version"

    withGpuSparkSession { spark =>
      withTempPath { tablePath =>
        val gpuDeltaLog = GpuDeltaLog.forTable(
          spark,
          tablePath.getAbsolutePath,
          Map.empty,
          new RapidsConf(Map.empty[String, String]))
        val txn = gpuDeltaLog.startTransaction()
        assert(txn.getClass.getSimpleName == "GpuOptimisticTransaction43x")

        val getWriterOptions = txn.getClass.getDeclaredMethods
          .find(_.getName == "getWriterOptions")
          .getOrElse(fail("Delta 4.3 transaction does not define getWriterOptions"))
        getWriterOptions.setAccessible(true)
        val writeOptions = new DeltaOptions(Map(
          parquetOutputTimestampType -> "TIMESTAMP_MICROS"),
          spark.sessionState.conf)
        val resolvedOptions = getWriterOptions.invoke(txn, Some(writeOptions))
          .asInstanceOf[Map[String, String]]

        assert(CaseInsensitiveMap(resolvedOptions)(parquetOutputTimestampType) ==
          "TIMESTAMP_MICROS")
        assert(resolvedOptions(parquetWriterVersion) == "v1")

        val encodeVariantStatsIfNeeded = txn.getClass.getDeclaredMethods
          .find(_.getName == "encodeVariantStatsIfNeeded")
          .getOrElse(fail("Delta 4.3 transaction does not define encodeVariantStatsIfNeeded"))
        encodeVariantStatsIfNeeded.setAccessible(true)
        val statsCollector = Literal.create(null,
          StructType(Seq(StructField("value", IntegerType))))
        val integerSchema = Seq(AttributeReference("value", IntegerType)())
        val variantSchema = Seq(AttributeReference("value", VariantType)())

        assert(encodeVariantStatsIfNeeded.invoke(txn, integerSchema, statsCollector) eq
          statsCollector)
        assert(encodeVariantStatsIfNeeded.invoke(txn, variantSchema, statsCollector)
          .getClass.getSimpleName == "EncodeNestedVariantAsZ85String")
      }
    }
  }

  test("Delta 4.3 is_managed_location filtering applies to 4.3.1 and 4.3.2.x") {
    Seq(null, "4.2.0", "4.3.", "4.3.x", "4.3.0", "4.3.0-rc1", "4.3.0-SNAPSHOT", "4.3.2",
      "4.3.2.", "4.3.2.x", "4.3.2.\u0663", "4.3.2.2-SNAPSHOT", "4.3.2.2.1", "4.3.3",
      "4.4.0").foreach { version =>
      assert(!DeltaRuntimeShim.shouldFilterIsManagedLocationProperty(version), s"$version")
    }
    Seq("4.3.1", "4.3.2.0", "4.3.2.2", "4.3.2.3", "4.3.2.10").foreach { version =>
      assert(DeltaRuntimeShim.shouldFilterIsManagedLocationProperty(version), version)
    }
    if (isDelta43) {
      assert(DeltaRuntimeShim.filterIsManagedLocationProperty ==
        DeltaRuntimeShim.shouldFilterIsManagedLocationProperty(io.delta.VERSION))
    } else {
      assert(!DeltaRuntimeShim.filterIsManagedLocationProperty)
    }
  }

  test("GPU Delta catalog matches CPU is_managed_location metadata behavior") {
    val schema = StructType(Seq(StructField("id", IntegerType)))
    withTempPath { rootDir =>
      val warehouseDir = new java.io.File(rootDir, "warehouse")
      val conf = new SparkConf()
        .set("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .set("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .set("spark.sql.warehouse.dir", warehouseDir.getAbsolutePath)
      // Build a dedicated session for static catalog/warehouse configs while still honoring
      // SPARK_CONF (e.g., spark.plugins= on CPU-only runners).
      TrampolineUtil.cleanupAnyExistingSession()
      val builder = SparkSession.builder()
        .master("local[1]")
        .config(conf)
        .config(RapidsConf.SQL_ENABLED.key, "true")
        .config("spark.plugins", "com.nvidia.spark.SQLPlugin")
        .appName(classOf[DeltaRuntimeShimSuite].getSimpleName)
      Option(System.getenv("SPARK_CONF")).foreach { raw =>
        raw.split(",").filter(_.contains("=")).foreach { entry =>
          val parts = entry.split("=", 2)
          builder.config(parts(0), parts(1))
        }
      }
      val spark = builder.getOrCreate()
      try {
        val catalogObj = spark.sessionState.catalogManager.catalog("spark_catalog")
        assert(catalogObj.isInstanceOf[DeltaCatalog],
          s"Expected DeltaCatalog for spark_catalog, got ${catalogObj.getClass.getName}")
        val cpuCatalog = catalogObj.asInstanceOf[DeltaCatalog]
        val gpuCatalog = DeltaRuntimeShim.getGpuDeltaCatalog(
          cpuCatalog, new RapidsConf(spark.sessionState.conf))

        val cpuDir = new java.io.File(rootDir, "cpu_tbl")
        val gpuDir = new java.io.File(rootDir, "gpu_tbl")
        val suffix = java.util.UUID.randomUUID().toString.replace("-", "")
        val cpuName = s"delta_mloc_cpu_$suffix"
        val gpuName = s"delta_mloc_gpu_$suffix"

        def makeProps(dir: java.io.File): util.Map[String, String] = {
          val props = new util.HashMap[String, String]()
          props.put(TableCatalog.PROP_PROVIDER, "delta")
          props.put(TableCatalog.PROP_LOCATION, dir.toURI.toString)
          props.put(TableCatalog.PROP_IS_MANAGED_LOCATION, "true")
          props.put("custom_prop", "abc")
          props
        }

        try {
          val cpuStaged = (cpuCatalog.stageCreate(
            Identifier.of(Array("default"), cpuName),
            schema,
            Array.empty[Transform],
            makeProps(cpuDir)): @nowarn("msg=stageCreate.*is deprecated"))
          cpuStaged.commitStagedChanges()

          val gpuStaged = (gpuCatalog.stageCreate(
            Identifier.of(Array("default"), gpuName),
            schema,
            Array.empty[Transform],
            makeProps(gpuDir)): @nowarn("msg=stageCreate.*is deprecated"))
          gpuStaged.commitStagedChanges()

          val cpuCfg = DeltaLog.forTable(spark, cpuDir.getAbsolutePath)
            .unsafeVolatileSnapshot.metadata.configuration
          val gpuCfg = DeltaLog.forTable(spark, gpuDir.getAbsolutePath)
            .unsafeVolatileSnapshot.metadata.configuration

          assert(gpuCfg == cpuCfg)
          assert(gpuCfg.get("custom_prop").contains("abc"))
          assert(gpuCfg.contains(TableCatalog.PROP_IS_MANAGED_LOCATION) ==
            !DeltaRuntimeShim.shouldFilterIsManagedLocationProperty(io.delta.VERSION))
        } finally {
          spark.sql(s"DROP TABLE IF EXISTS default.$cpuName")
          spark.sql(s"DROP TABLE IF EXISTS default.$gpuName")
        }
      } finally {
        spark.stop()
        TrampolineUtil.cleanupAnyExistingSession()
      }
    }
  }
}
