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

import java.io.IOException
import java.nio.charset.{Charset, StandardCharsets}
import java.util.Locale

import scala.collection.JavaConverters._

import ai.rapids.cudf
import ai.rapids.cudf.{ColumnVector, DType, HostMemoryBuffer, Scalar, Schema, Table}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.jni.{CastStrings, GpuSplitAndRetryOOM}
import com.nvidia.spark.rapids.perf.HistorySizedFileScan
import com.nvidia.spark.rapids.shims.{ColumnDefaultValuesShims, ShimFilePartitionReaderFactory}
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path

import org.apache.spark.broadcast.Broadcast
import org.apache.spark.internal.Logging
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.csv.{CSVOptions, GpuCsvUtils}
import org.apache.spark.sql.catalyst.expressions.Expression
import org.apache.spark.sql.catalyst.util.PermissiveMode
import org.apache.spark.sql.connector.read._
import org.apache.spark.sql.execution.datasources.{PartitionedFile, PartitioningAwareFileIndex}
import org.apache.spark.sql.execution.datasources.csv.CSVDataSource
import org.apache.spark.sql.execution.datasources.v2._
import org.apache.spark.sql.execution.datasources.v2.csv.CSVScan
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{CorrectedTimeParserPolicy, LegacyTimeParserPolicy}
import org.apache.spark.sql.sources.Filter
import org.apache.spark.sql.types._
import org.apache.spark.sql.util.CaseInsensitiveStringMap
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.util.SerializableConfiguration

trait ScanWithMetrics {
  //this is initialized by the exec post creation
  var metrics : Map[String, GpuMetric] = Map.empty
}

object GpuCSVScan extends Logging {
  private def tryLoadCharset(name: String): Option[Charset] = {
    try {
      Some(Charset.forName(name))
    } catch {
      case _: IllegalArgumentException =>
        logWarning(s"Failed to load charset for '$name'")
        None
    }
  }

  private def legacyCharsetEnabled(): Boolean = {
    try {
      // Use reflection to determine if this conf is defined to avoid the
      // complicated shim things due to only a boolean diff in CSV read.
      SQLConf.getClass.getMethod("LEGACY_JAVA_CHARSETS")
      // Spark 4.0.0 or later, since this conf is defined, so get the value from it.
      SQLConf.get.getConfString("spark.sql.legacy.javaCharsets", "false").toBoolean
    } catch {
      case _: NoSuchMethodException =>
        // Spark before 4.0.0, no this conf, so always returns true
        true
    }
  }

  private val utf8Charsets: Set[Charset] = Set(
    StandardCharsets.UTF_8,
    StandardCharsets.US_ASCII)

  // May have more in the future
  private def supportedCharsets(): Set[Charset] = {
    // Spark restricts charsets in CSV from 4.0.0.
    // See https://issues.apache.org/jira/browse/SPARK-48857
    if (legacyCharsetEnabled()) {
      utf8Charsets ++ tryLoadCharset("GBK")
    } else {
      utf8Charsets
    }
  }

  private def isSupportedCharset(name: String): Boolean = {
    try {
      name != null && supportedCharsets().contains(Charset.forName(name))
    } catch {
      case _: IllegalArgumentException => false
    }
  }

  def isUTF8Charset(charset: Charset): Boolean = utf8Charsets.contains(charset)

  def unsupportedLocaleForDecimalMessage(locale: Locale): String =
    s"GpuCSVScan only supports Locale.US decimal parsing, got $locale"

  def tagSupport(scanMeta: ScanMeta[CSVScan]) : Unit = {
    val scan = scanMeta.wrapped
    tagSupport(
      scan.sparkSession,
      scan.dataSchema,
      scan.readDataSchema,
      scan.options.asScala.toMap,
      scanMeta)
  }

  def tagSupport(
      sparkSession: SparkSession,
      dataSchema: StructType,
      readSchema: StructType,
      options: Map[String, String],
      meta: RapidsMeta[_, _, _]): Unit = {
    val parsedOptions: CSVOptions = new CSVOptions(
      options,
      columnPruning = sparkSession.sessionState.conf.csvColumnPruning,
      sparkSession.sessionState.conf.sessionLocalTimeZone,
      sparkSession.sessionState.conf.columnNameOfCorruptRecord)

    if (!meta.conf.isCsvEnabled) {
      meta.willNotWorkOnGpu("CSV input and output has been disabled. To enable set" +
        s"${RapidsConf.ENABLE_CSV} to true")
    }

    if (!meta.conf.isCsvReadEnabled) {
      meta.willNotWorkOnGpu("CSV input has been disabled. To enable set" +
        s"${RapidsConf.ENABLE_CSV_READ} to true")
    }

    if (!parsedOptions.enforceSchema) {
      meta.willNotWorkOnGpu("GpuCSVScan always enforces schemas")
    }

    if (dataSchema == null || dataSchema.isEmpty) {
      meta.willNotWorkOnGpu("GpuCSVScan requires a specified data schema")
    }

    if (parsedOptions.delimiter.length > 1) {
      meta.willNotWorkOnGpu("GpuCSVScan does not support multi-character delimiters")
    }

    if (parsedOptions.delimiter.codePointAt(0) > 127) {
      meta.willNotWorkOnGpu("GpuCSVScan does not support non-ASCII delimiters")
    }

    if (parsedOptions.quote > 127) {
      meta.willNotWorkOnGpu("GpuCSVScan does not support non-ASCII quote chars")
    }

    if (parsedOptions.comment > 127) {
      meta.willNotWorkOnGpu("GpuCSVScan does not support non-ASCII comment chars")
    }

    if (parsedOptions.escape != '\\') {
      meta.willNotWorkOnGpu("GpuCSVScan does not support modified escape chars")
    }

    if (parsedOptions.charToEscapeQuoteEscaping.isDefined) {
      meta.willNotWorkOnGpu("GPU CSV Parsing does not support charToEscapeQuoteEscaping")
    }

    if (!isSupportedCharset(parsedOptions.charset)) {
      meta.willNotWorkOnGpu(s"GpuCSVScan only supports " +
        s"${supportedCharsets().mkString("[", ", ", "]")} encoded data")
    }

    // TODO parsedOptions.ignoreLeadingWhiteSpaceInRead cudf always does this, but not for strings
    // TODO parsedOptions.ignoreTrailingWhiteSpaceInRead cudf always does this, but not for strings
    // TODO parsedOptions.multiLine cudf always does this, but it is not the default and it is not
    //  consistent

    if (parsedOptions.lineSeparator.getOrElse("\n") != "\n") {
      meta.willNotWorkOnGpu("GpuCSVScan only supports \"\\n\" as a line separator")
    }

    if (parsedOptions.parseMode != PermissiveMode) {
      meta.willNotWorkOnGpu("GpuCSVScan only supports Permissive CSV parsing")
    }

    // TODO parsedOptions.nanValue This is here by default so we should support it, but cudf
    // make it null https://github.com/NVIDIA/spark-rapids/issues/125
    parsedOptions.positiveInf.toLowerCase() match {
      case "inf" | "+inf" | "infinity" | "+infinity" =>
      case _ =>
        meta.willNotWorkOnGpu(s"the positive infinity value '${parsedOptions.positiveInf}'" +
            s" is not supported'")
    }
    parsedOptions.negativeInf.toLowerCase() match {
      case "-inf" | "-infinity" =>
      case _ =>
        meta.willNotWorkOnGpu(s"the positive infinity value '${parsedOptions.positiveInf}'" +
            s" is not supported'")
    }
    if (parsedOptions.maxCharsPerColumn != -1) {
      meta.willNotWorkOnGpu("GpuCSVScan does not support maxCharsPerColumn")
    }

    // parsedOptions.maxColumns was originally a performance optimization but is not used any more

    val types = readSchema.map(_.dataType).toSet
    if (supportsCorrectedDateParsing(parsedOptions)) {
      // Empty projections still decode the smallest data field to obtain the row count.
      val fields = if (readSchema.isEmpty && dataSchema != null && dataSchema.nonEmpty) {
        Array(dataSchema.min(Ordering.by[StructField, Integer](_.dataType.defaultSize)))
      } else {
        readSchema.fields
      }
      fields.filter(_.dataType == DateType).foreach { field =>
        GpuCsvUtils.dateFormatInRead(parsedOptions, field.metadata).foreach { format =>
          if (!correctedDateFormats.contains(format)) {
            meta.willNotWorkOnGpu(
                s"CSV date format '$format' for column '${field.name}' is not supported")
          }
        }
      }
    }
    if (GpuOverrides.getTimeParserPolicy == LegacyTimeParserPolicy &&
        (types.contains(DateType) ||
        types.contains(TimestampType))) {
      // Spark's CSV parser will parse the string "2020-50-16" to the date 2024/02/16 when
      // timeParserPolicy is set to LEGACY mode and we would reject this as an invalid date
      // so we fall back to CPU
      meta.willNotWorkOnGpu(s"GpuCSVScan does not support timeParserPolicy=LEGACY")
    }

    if (types.contains(DateType)) {
      if (!supportsCorrectedDateParsing(parsedOptions)) {
        GpuTextBasedDateUtils.tagCudfFormat(meta,
          GpuCsvUtils.dateFormatInRead(parsedOptions), parseString = true)
      }

      if (supportsCorrectedDateParsing(parsedOptions) &&
          (parsedOptions.ignoreLeadingWhiteSpaceInRead ||
            parsedOptions.ignoreTrailingWhiteSpaceInRead)) {
        // Univocity trims only unquoted fields. cuDF returns the same string for quoted
        // and unquoted whitespace, so the date parser cannot recover that distinction.
        meta.willNotWorkOnGpu("GPU CSV date parsing does not support " +
          "ignoreLeadingWhiteSpace or ignoreTrailingWhiteSpace")
      }

      // For date type, whether the timezone needs to be checked depends on the time parser policy.
      //
      // In CSV, Spark's UnivocityParser uses DateFormatter to parse a string as DateType. Under
      // CORRECTED, DateFormatter parses directly to proleptic Gregorian epoch days. It does not
      // convert through java.util.Date, so the session timezone has no effect.
      //
      // Under LEGACY, DateFormatter uses LegacyFastDateFormatter, which is based on Apache Commons
      // FastDateFormat. It parses into java.util.Date based on the JVM default timezone, then
      // converts it to java.sql.Date. Spark's date conversion utilities finally rebase Julian days
      // to proleptic Gregorian days considering the offset to UTC, so timezone can affect the
      // result.
      //
      // EXCEPTION may also invoke the legacy formatter when comparing parser behavior. Therefore,
      // keep the conservative non-UTC fallback for LEGACY and EXCEPTION.
      if (GpuOverrides.getTimeParserPolicy != CorrectedTimeParserPolicy &&
          !GpuOverrides.isUTCTimezone(parsedOptions.zoneId)) {
        meta.willNotWorkOnGpu(s"Not supported timezone type ${parsedOptions.zoneId}.")
      }
    }

    if (types.contains(TimestampType)) {
      GpuTextBasedDateUtils.tagCudfFormat(meta,
        GpuCsvUtils.timestampFormatInRead(parsedOptions), parseString = true)

      if (!GpuOverrides.isUTCTimezone(parsedOptions.zoneId)) {
        meta.willNotWorkOnGpu(s"Not supported timezone type ${parsedOptions.zoneId}.")
      }
    }
    // TODO parsedOptions.emptyValueInRead

    if (GpuCsvUtils.enableDateTimeParsingFallback(parsedOptions) &&
        (types.contains(TimestampType) ||
          (types.contains(DateType) && !supportsCorrectedDateParsing(parsedOptions)))) {
      meta.willNotWorkOnGpu(s"GpuCSVScan does not support enableDateTimeParsingFallback")
    }

    if (!meta.conf.isCsvFloatReadEnabled && types.contains(FloatType)) {
      meta.willNotWorkOnGpu("CSV reading is not 100% compatible when reading floats. " +
        s"To enable it please set ${RapidsConf.ENABLE_READ_CSV_FLOATS} to true.")
    }

    if (!meta.conf.isCsvDoubleReadEnabled && types.contains(DoubleType)) {
      meta.willNotWorkOnGpu("CSV reading is not 100% compatible when reading doubles. " +
        s"To enable it please set ${RapidsConf.ENABLE_READ_CSV_DOUBLES} to true.")
    }

    if (!meta.conf.isCsvDecimalReadEnabled && types.exists(_.isInstanceOf[DecimalType])) {
      meta.willNotWorkOnGpu("CSV reading is not 100% compatible when reading decimals. " +
        s"To enable it please set ${RapidsConf.ENABLE_READ_CSV_DECIMALS} to true.")
    }

    if (parsedOptions.locale != Locale.US && types.exists(_.isInstanceOf[DecimalType])) {
      meta.willNotWorkOnGpu(GpuCSVScan.unsupportedLocaleForDecimalMessage(parsedOptions.locale))
    }

    if (ColumnDefaultValuesShims.hasExistenceDefaultValues(readSchema)) {
      meta.willNotWorkOnGpu("GpuCSVScan does not support default values in schema")
    }

    FileFormatChecks.tag(meta, readSchema, CsvFormatType, ReadFileOp)
  }

  // CSV formats require independent validation. Adding an expression format must not
  // implicitly enable it for CSV date parsing.
  private val correctedDateFormats: Set[String] = Set(
    "yyyy-MM-dd",
    "yyyy/MM/dd",
    "yyyy-MM",
    "yyyy/MM",
    "dd/MM/yyyy",
    "yyyy-MM-dd HH:mm:ss",
    "MM-dd",
    "MM/dd",
    "dd-MM",
    "dd/MM",
    "MM/yyyy",
    "MM-yyyy",
    "MM/dd/yyyy",
    "MM-dd-yyyy",
    "MMyyyy")

  def supportsCorrectedDateParsing(options: CSVOptions): Boolean =
    GpuOverrides.getTimeParserPolicy == CorrectedTimeParserPolicy &&
      options.dateFormatInRead.forall(correctedDateFormats.contains)
}

case class GpuCSVScan(
    sparkSession: SparkSession,
    fileIndex: PartitioningAwareFileIndex,
    dataSchema: StructType, // original schema passed in by the user (all the data)
    readDataSchema: StructType, // schema for data being read (including dropped columns)
    readPartitionSchema: StructType, // schema for the parts that come from the file path
    options: CaseInsensitiveStringMap,
    partitionFilters: Seq[Expression],
    dataFilters: Seq[Expression],
    maxReaderBatchSizeRows: Integer,
    maxReaderBatchSizeBytes: Long,
    maxGpuColumnSizeBytes: Long)
  extends TextBasedFileScan(sparkSession, options) with GpuScan with HistorySizedFileScan {

  /** The GPU CSV reader takes no data source filters. */
  override def pushedFilters: Array[Filter] = Array.empty

  private lazy val parsedOptions: CSVOptions = new CSVOptions(
    options.asScala.toMap,
    columnPruning = sparkSession.sessionState.conf.csvColumnPruning,
    sparkSession.sessionState.conf.sessionLocalTimeZone,
    sparkSession.sessionState.conf.columnNameOfCorruptRecord)

  override def isSplitable(path: Path): Boolean = {
    CSVDataSource(parsedOptions).isSplitable && super.isSplitable(path)
  }

  override def getFileUnSplittableReason(path: Path): String = {
    assert(!isSplitable(path))
    if (!super.isSplitable(path)) {
      super.getFileUnSplittableReason(path)
    } else {
      "the csv datasource is set multiLine mode"
    }
  }

  override def createReaderFactory(): PartitionReaderFactory = observed {
    val caseSensitiveMap = options.asCaseSensitiveMap.asScala.toMap
    // Hadoop Configurations are case sensitive.
    val hadoopConf = sparkSession.sessionState.newHadoopConfWithOptions(caseSensitiveMap)
    val broadcastedConf = sparkSession.sparkContext.broadcast(
      new SerializableConfiguration(hadoopConf))

    GpuCSVPartitionReaderFactory(sparkSession.sessionState.conf, broadcastedConf,
      dataSchema, readDataSchema, readPartitionSchema, parsedOptions, maxReaderBatchSizeRows,
      maxReaderBatchSizeBytes, maxGpuColumnSizeBytes, metrics, options.asScala.toMap)
  }

  // overrides nothing in 330
  def withFilters(
      partitionFilters: Seq[Expression], dataFilters: Seq[Expression]): FileScan =
    this.copy(partitionFilters = partitionFilters, dataFilters = dataFilters)

  override def withInputFile(): GpuScan = this

  override def equals(obj: Any): Boolean = obj match {
    case c: GpuCSVScan =>
      super.equals(c) && dataSchema == c.dataSchema && options == c.options &&
      maxReaderBatchSizeRows == c.maxReaderBatchSizeRows &&
      maxReaderBatchSizeBytes == c.maxReaderBatchSizeBytes &&
        maxGpuColumnSizeBytes == c.maxGpuColumnSizeBytes
    case _ => false
  }

  override def hashCode(): Int = super.hashCode()
}

case class GpuCSVPartitionReaderFactory(
    sqlConf: SQLConf,
    broadcastedConf: Broadcast[SerializableConfiguration],
    dataSchema: StructType,
    readDataSchema: StructType,
    partitionSchema: StructType, // TODO need to filter these out, or support pulling them in.
                                 // These are values from the file name/path itself
    parsedOptions: CSVOptions,
    maxReaderBatchSizeRows: Integer,
    maxReaderBatchSizeBytes: Long,
    maxGpuColumnSizeBytes: Long,
    metrics: Map[String, GpuMetric],
    @transient params: Map[String, String]) extends ShimFilePartitionReaderFactory(params) {

  override def buildReader(partitionedFile: PartitionedFile): PartitionReader[InternalRow] = {
    throw new IllegalStateException("ROW BASED PARSING IS NOT SUPPORTED ON THE GPU...")
  }

  override def buildColumnarReader(partFile: PartitionedFile): PartitionReader[ColumnarBatch] = {
    val conf = broadcastedConf.value.value
    val reader = new CSVPartitionReader(conf, partFile, dataSchema,
      readDataSchema, parsedOptions, maxReaderBatchSizeRows, maxReaderBatchSizeBytes, metrics)
    ColumnarPartitionReaderWithPartitionValues.newReader(partFile, reader, partitionSchema,
      maxGpuColumnSizeBytes)
  }
}

abstract class CSVPartitionReaderBase[BUFF <: LineBufferer, FACT <: LineBuffererFactory[BUFF]](
    conf: Configuration,
    partFile: PartitionedFile,
    dataSchema: StructType,
    readDataSchema: StructType,
    parsedOptions: CSVOptions,
    maxRowsPerChunk: Integer,
    maxBytesPerChunk: Long,
    execMetrics: Map[String, GpuMetric],
    bufferFactory: FACT) extends
    GpuTextBasedPartitionReader[BUFF, FACT](conf, partFile,
      dataSchema, readDataSchema, parsedOptions.lineSeparatorInRead, maxRowsPerChunk,
      maxBytesPerChunk, execMetrics, bufferFactory, Charset.forName(parsedOptions.charset)) {

  override protected def readToTables(
      dataBuffer: BUFF,
      cudfDataSchema: Schema,
      readDataSchema: StructType,
      cudfReadDataSchema: Schema,
      isFirstChunk: Boolean,
      decodeTime: GpuMetric): Iterator[Table] = {
    Iterator.single(readToTable(dataBuffer, cudfDataSchema, readDataSchema,
      cudfReadDataSchema, isFirstChunk, decodeTime))
  }

  /**
   * Read the host buffer to GPU table
   * @param dataBuffer where the data is buffered
   * @param cudfDataSchema the cudf schema of the data
   * @param readDataSchema the Spark schema describing what will be read
   * @param cudfReadDataSchema the cudf schema of just the data we want to read.
   * @param isFirstChunk if it is the first chunk
   * @return table
   */
  def readToTable(
    dataBuffer: BUFF,
    cudfDataSchema: Schema,
    readDataSchema: StructType,
    cudfReadDataSchema: Schema,
    isFirstChunk: Boolean,
    decodeTime: GpuMetric): Table

  /**
   * File format short name used for logging and other things to uniquely identity
   * which file format is being used.
   *
   * @return the file format short name
   */
  override def getFileFormatShortName: String = "CSV"

  /**
   * CSV supports "true" and "false" (case-insensitive) as valid boolean values.
   */
  override def castStringToBool(input: ColumnVector): ColumnVector = {
    val lowerStripped = withResource(input.strip()) {
      _.lower()
    }

    val (isTrue, isValidBool) = withResource(lowerStripped) { _ =>
      val isTrueRes = withResource(Scalar.fromString(true.toString)) {
        lowerStripped.equalTo
      }
      val isValidBoolRes = closeOnExcept(isTrueRes) { _ =>
        withResource(ColumnVector.fromStrings(true.toString, false.toString)) {
          lowerStripped.contains
        }
      }
      (isTrueRes, isValidBoolRes)
    }
    withResource(Seq(isTrue, isValidBool)) { _ =>
      withResource(Scalar.fromNull(DType.BOOL8)) {
        isValidBool.ifElse(isTrue, _)
      }
    }
  }

  override def castStringToDecimal(input: ColumnVector, dt: DecimalType): ColumnVector = {
    if (parsedOptions.locale == Locale.US) {
      withResource(Scalar.fromString(",")) { groupingSeparator =>
        withResource(Scalar.fromString("")) { emptyString =>
          withResource(input.stringReplace(groupingSeparator, emptyString)) { withoutGrouping =>
            CastStrings.toDecimal(withoutGrouping, false, dt.precision, -dt.scale)
          }
        }
      }
    } else {
      throw new IllegalStateException(
        GpuCSVScan.unsupportedLocaleForDecimalMessage(parsedOptions.locale))
    }
  }

  override def dateFormat: Option[String] = Some(GpuCsvUtils.dateFormatInRead(parsedOptions))
  override def timestampFormat: String = GpuCsvUtils.timestampFormatInRead(parsedOptions)

  private lazy val enableDateParsingFallback = GpuCsvUtils.enableDateParsingFallback(parsedOptions)

  override def castStringToDate(input: ColumnVector, dt: DType,
      field: StructField): ColumnVector = {
    if (GpuCSVScan.supportsCorrectedDateParsing(parsedOptions)) {
      CastStrings.parseCsvDate(
          input, GpuCsvUtils.dateFormatInRead(parsedOptions, field.metadata).orNull,
          enableDateParsingFallback,
          GpuTextBasedDateUtils.dateParsingTrimsControls)
    } else {
      super.castStringToDate(input, dt)
    }
  }
}


object CSVPartitionReader {
  private def startsWithBom(buffer: HostMemoryBuffer, offset: Long, size: Long): Boolean = {
    size - offset >= 3 && buffer.getByte(offset) == 0xef.toByte &&
      buffer.getByte(offset + 1) == 0xbb.toByte && buffer.getByte(offset + 2) == 0xbf.toByte
  }

  private def offsetAfterLine(buffer: HostMemoryBuffer, size: Long, start: Long): Long = {
    var pos = start
    while (pos < size && buffer.getByte(pos) != '\n'.toByte) {
      pos += 1
    }
    math.min(pos + 1, size)
  }

  private def headerStart(buffer: HostMemoryBuffer, size: Long, comment: Byte): Long = {
    // cuDF ignores a UTF-8 BOM before checking for leading comments and the header.
    var pos = if (startsWithBom(buffer, 0, size)) 3L else 0L
    while (pos < size && buffer.getByte(pos) == '\n'.toByte) {
      pos += 1
    }
    while (pos < size && comment != 0 && buffer.getByte(pos) == comment) {
      pos = offsetAfterLine(buffer, size, pos)
    }
    pos
  }

  private[rapids] case class CsvReadChunk(
      buffer: HostMemoryBuffer,
      hasHeader: Boolean,
      comment: Byte) extends AutoCloseable {
    override def close(): Unit = buffer.close()

    private def splitOffsets: (Long, Long) = {
      val size = buffer.getLength
      val headerEnd = if (hasHeader) {
        offsetAfterLine(buffer, size, headerStart(buffer, size, comment))
      } else {
        0L
      }
      val leftEnd = GpuTextBasedPartitionReader.findSplitOffset(buffer, headerEnd)
      // Keep the preceding newline so cuDF cannot strip an interior U+FEFF as a file BOM.
      val rightStart = if (startsWithBom(buffer, leftEnd, size)) {
        leftEnd - 1
      } else {
        leftEnd
      }
      if (rightStart <= 0 || leftEnd >= size || leftEnd < headerEnd) {
        throw new GpuSplitAndRetryOOM("CSV input cannot be split at a record boundary")
      }
      (leftEnd, rightStart)
    }

    def split(): Seq[CsvReadChunk] = withResource(this) { _ =>
      val (leftEnd, rightStart) = splitOffsets
      closeOnExcept(buffer.slice(0, leftEnd)) { left =>
        val right = buffer.slice(rightStart, buffer.getLength - rightStart)
        Seq(CsvReadChunk(left, hasHeader, comment), CsvReadChunk(right, false, comment))
      }
    }
  }

  private[rapids] def readToTables(
      dataBufferer: HostLineBufferer,
      cudfSchema: Schema,
      decodeTime: GpuMetric,
      csvOpts: Boolean => cudf.CSVOptions,
      hasHeader: Boolean,
      comment: Byte,
      partFile: PartitionedFile,
      readColumnIndices: Seq[Int] = Seq.empty): Iterator[Table] with AutoCloseable = {
    var firstRow = dataBufferer match {
      case csv: CsvHostLineBufferer => csv.firstRow.map { row =>
        val indices = if (readColumnIndices.isEmpty) row.indices else readColumnIndices
        indices.map(row(_)).toArray
      }
      case _ => None
    }
    val size = dataBufferer.getLength
    val chunks = if (size == 0) None else {
      val buffer = withResource(dataBufferer.getBufferAndRelease)(_.slice(0, size))
      Some(closeOnExcept(buffer) { _ =>
        RmmRapidsRetryIterator.withRetry(CsvReadChunk(buffer, hasHeader, comment),
          (chunk: CsvReadChunk) => chunk.split()) { chunk =>
          NvtxIdWithMetrics(NvtxRegistry.CSV_DECODE, decodeTime) {
            Table.readCSV(cudfSchema, csvOpts(chunk.hasHeader), chunk.buffer, 0,
              chunk.buffer.getLength)
          }
        }
      })
    }
    new Iterator[Table] with AutoCloseable {
      override def hasNext: Boolean = firstRow.nonEmpty || chunks.exists(_.hasNext)
      override def next(): Table = {
        try {
          firstRow match {
            case Some(row) =>
              firstRow = None
              RmmRapidsRetryIterator.withRetryNoSplit {
                withResource(row.safeMap(value => ColumnVector.fromStrings(value))) { columns =>
                  new Table(columns: _*)
                }
              }
            case None => chunks.get.next()
          }
        } catch {
          case e: Exception => throw new IOException(s"Error when processing file [$partFile]", e)
        }
      }
      override def close(): Unit = {
        firstRow = None
        chunks.foreach(_.close())
      }
    }
  }

  def readToTable(
      dataBufferer: HostLineBufferer,
      cudfSchema: Schema,
      decodeTime: GpuMetric,
      csvOpts: cudf.CSVOptions.Builder,
      formatName: String,
      partFile: PartitionedFile): Table = {
    val dataSize = dataBufferer.getLength
    try {
      RmmRapidsRetryIterator.withRetryNoSplit(dataBufferer.getBufferAndRelease) { dataBuffer =>
        NvtxIdWithMetrics(NvtxRegistry.CSV_DECODE, decodeTime) {
          Table.readCSV(cudfSchema, csvOpts.build, dataBuffer, 0, dataSize)
        }
      }
    } catch {
      case e: Exception =>
        throw new IOException(s"Error when processing file [$partFile]", e)
    }
  }
}

class CSVPartitionReader(
    conf: Configuration,
    partFile: PartitionedFile,
    dataSchema: StructType,
    readDataSchema: StructType,
    parsedOptions: CSVOptions,
    maxRowsPerChunk: Integer,
    maxBytesPerChunk: Long,
    execMetrics: Map[String, GpuMetric]) extends
  CSVPartitionReaderBase[HostLineBufferer,
    LineBuffererFactory[HostLineBufferer]](conf, partFile,
    dataSchema, readDataSchema, parsedOptions, maxRowsPerChunk,
    maxBytesPerChunk, execMetrics,
    // In multiLine mode, empty lines within quoted fields are
    // legitimate data and must not be filtered out.
    if (parsedOptions.multiLine) HostLineBuffererFactory
    else new FilterCsvEmptyHostLineBuffererFactory(parsedOptions, dataSchema.length,
      partFile.start == 0 && parsedOptions.headerFlag)) {

  private var headerPending = partFile.start == 0 && parsedOptions.headerFlag

  override protected def readToTables(
      dataBufferer: HostLineBufferer,
      cudfDataSchema: Schema,
      readDataSchema: StructType,
      cudfReadDataSchema: Schema,
      isFirstChunk: Boolean,
      decodeTime: GpuMetric): Iterator[Table] = {
    if (parsedOptions.multiLine) {
      // Physical newlines are not record boundaries for multiline CSV.
      super.readToTables(dataBufferer, cudfDataSchema, readDataSchema, cudfReadDataSchema,
        isFirstChunk, decodeTime)
    } else {
      val hasHeader = headerPending
      if (headerPending && CSVPartitionReader.headerStart(dataBufferer.getBuffer,
          dataBufferer.getLength, parsedOptions.comment.toByte) < dataBufferer.getLength) {
        // A header-only chunk consumes the header, but a comment-only chunk does not.
        headerPending = false
      }
      CSVPartitionReader.readToTables(dataBufferer, cudfDataSchema, decodeTime,
        hasHeader => buildCsvOptions(parsedOptions, readDataSchema, hasHeader).build(),
        hasHeader, parsedOptions.comment.toByte, partFile,
        readDataSchema.fieldNames.map(dataSchema.fieldIndex).toSeq)
    }
  }

  def buildCsvOptions(
      parsedOptions: CSVOptions,
      schema: StructType,
      hasHeader: Boolean): cudf.CSVOptions.Builder = {
    val builder = cudf.CSVOptions.builder()
    builder.withDelim(parsedOptions.delimiter.charAt(0))
    builder.hasHeader(hasHeader)
    // TODO parsedOptions.parseMode
    builder.withQuote(parsedOptions.quote)
    builder.withComment(parsedOptions.comment)
    builder.withNullValue(parsedOptions.nullValue)
    builder.includeColumn(schema.fields.map(_.name): _*)
    builder
  }

  /**
   * Read the host buffer to GPU table
   *
   * @param dataBufferer   buffered data to be parsed
   * @param cudfDataSchema     the cudf schema of the data
   * @param readDataSchema the Spark schema describing what will be read
   * @param isFirstChunk   if it is the first chunk
   * @return table
   */
  override def readToTable(
      dataBufferer: HostLineBufferer,
      cudfDataSchema: Schema,
      readDataSchema: StructType,
      cudfReadDataSchema: Schema,
      isFirstChunk: Boolean,
      decodeTime: GpuMetric): Table = {
    val hasHeader = isFirstChunk && parsedOptions.headerFlag
    val csvOpts = buildCsvOptions(parsedOptions, readDataSchema, hasHeader)
    CSVPartitionReader.readToTable(dataBufferer, cudfDataSchema, decodeTime, csvOpts,
      getFileFormatShortName, partFile)
  }
}
