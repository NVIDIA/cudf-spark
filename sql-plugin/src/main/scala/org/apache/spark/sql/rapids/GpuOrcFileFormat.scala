/*
 * Copyright (c) 2020-2026, NVIDIA CORPORATION.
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

package org.apache.spark.sql.rapids

import java.nio.file.{Files, Paths}
import java.time.{ZoneId, ZoneOffset}
import java.util.TimeZone

import scala.collection.JavaConverters._

import ai.rapids.cudf._
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.jni.fileio.RapidsFileIO
import com.nvidia.spark.rapids.shims.OrcShims
import org.apache.hadoop.mapred.JobConf
import org.apache.hadoop.mapreduce.{Job, TaskAttemptContext}
import org.apache.orc.OrcConf
import org.apache.orc.OrcConf._
import org.apache.orc.mapred.OrcStruct

import org.apache.spark.SPARK_VERSION_SHORT
import org.apache.spark.internal.Logging
import org.apache.spark.sql.{SPARK_VERSION_METADATA_KEY, SparkSession}
import org.apache.spark.sql.catalyst.util.CaseInsensitiveMap
import org.apache.spark.sql.execution.datasources.FileFormat
import org.apache.spark.sql.execution.datasources.orc.{OrcFileFormat, OrcOptions, OrcUtils}
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch

object GpuOrcFileFormat extends Logging {
  // The classname used when Spark is configured to use the Hive implementation for ORC.
  // Spark is not always compiled with Hive support so we cannot import from Spark jars directly.
  private val HIVE_IMPL_CLASS = "org.apache.spark.sql.hive.orc.OrcFileFormat"

  // Some tzdata installations omit alias files. Match cuDF's fallback to tzdata.zi Link entries.
  private lazy val writerTimezoneAliases: Map[String, String] = {
    val tzdata = Paths.get("/usr/share/zoneinfo/tzdata.zi")
    if (Files.isRegularFile(tzdata)) {
      Files.readAllLines(tzdata).asScala.flatMap { line =>
        val fields = line.split("\\s+")
        if (fields.length >= 3 && (fields(0) == "L" || fields(0) == "Link")) {
          Some(fields(2) -> fields(1))
        } else {
          None
        }
      }.toMap
    } else {
      Map.empty
    }
  }

  private[rapids] def writerTimezoneId: String = ZoneId.systemDefault() match {
    case timezone if GpuOverrides.isUTCTimezone(timezone) => "UTC"
    // Java resolves EST/MST/HST to offsets, but cuDF can resolve their original TZif names.
    case _: ZoneOffset => TimeZone.getDefault.getID
    case timezone => timezone.getId
  }

  private def supportsWriterTimezone(timezone: String): Boolean = {
    def resolvesToFile(name: String, visited: Set[String]): Boolean = {
      Files.isRegularFile(Paths.get("/usr/share/zoneinfo", name)) ||
        (!visited.contains(name) && writerTimezoneAliases.get(name).exists { target =>
          resolvesToFile(target, visited + name)
        })
    }
    timezone == "UTC" || resolvesToFile(timezone, Set.empty)
  }

  def isSparkOrcFormat(cls: Class[_ <: FileFormat]): Boolean = {
    cls == classOf[OrcFileFormat] || cls.getCanonicalName.equals(HIVE_IMPL_CLASS)
  }

  def tagGpuSupport(meta: RapidsMeta[_, _, _],
                    spark: SparkSession,
                    options: Map[String, String],
                    schema: StructType): Option[GpuOrcFileFormat] = {

    if (!meta.conf.isOrcEnabled) {
      meta.willNotWorkOnGpu("ORC input and output has been disabled. To enable set" +
        s"${RapidsConf.ENABLE_ORC} to true")
    }

    if (!meta.conf.isOrcWriteEnabled) {
      meta.willNotWorkOnGpu("ORC output has been disabled. To enable set" +
        s"${RapidsConf.ENABLE_ORC_WRITE} to true")
    }

    val keyProviderPath = options.getOrElse("hadoop.security.key.provider.path", "")
    val keyProvider = options.getOrElse("orc.key.provider", "")
    val encrypt = options.getOrElse("orc.encrypt", "")
    val mask = options.getOrElse("orc.mask", "")

    if (keyProvider.nonEmpty || keyProviderPath.nonEmpty || encrypt.nonEmpty || mask.nonEmpty) {
      meta.willNotWorkOnGpu("Encryption is not yet supported on GPU. If encrypted ORC " +
          "writes are not required unset the \"hadoop.security.key.provider.path\" and " +
          "\"orc.key.provider\" and \"orc.encrypt\" and \"orc.mask\"")
    }

    val hasBools = schema.exists { field =>
      TrampolineUtil.dataTypeExistsRecursively(field.dataType, t =>
        t.isInstanceOf[BooleanType])
    }

    val types = schema.map(_.dataType).toSet
    val hasDates = types.exists { dataType =>
      TrampolineUtil.dataTypeExistsRecursively(dataType, _.isInstanceOf[DateType])
    }
    if (hasDates && !meta.conf.isOrcDateWriteEnabled) {
      // The cuDF writer does not emit ORC calendar metadata. Without it, readers choose the
      // calendar from orc.proleptic.gregorian.default and can reinterpret pre-1582 dates.
      meta.willNotWorkOnGpu("Writing ORC dates is not supported on GPU because the cuDF " +
        "writer does not emit calendar metadata. To allow writes when every DATE value is " +
        "on or after 1582-10-15, set " + RapidsConf.ENABLE_ORC_DATE_WRITE.key + " to true")
    }

    // cuDF resolves writer timezones under /usr/share/zoneinfo. Java custom offsets and some
    // legacy IDs (for example, SystemV/EST5) do not name TZif files, so keep them on the CPU.
    if (types.exists(GpuOverrides.isOrContainsTimestamp) &&
        !supportsWriterTimezone(writerTimezoneId)) {
      meta.willNotWorkOnGpu("Writing ORC timestamps requires a named JVM timezone " +
        s"supported by the system timezone database: ${ZoneId.systemDefault()}")
    }

    if (hasBools && !meta.conf.isOrcBoolTypeEnabled) {
      meta.willNotWorkOnGpu("Nullable Booleans can not work in certain cases with ORC writer." +
        "See https://github.com/rapidsai/cudf/issues/6763")
    }
    FileFormatChecks.tag(meta, schema, OrcFormatType, WriteFileOp)

    val sqlConf = spark.sessionState.conf

    val parameters = CaseInsensitiveMap(options)
    val hadoopConf = spark.sessionState.newHadoopConfWithOptions(options)

    case class ConfDataForTagging(orcConf: OrcConf, defaultValue: Any, message: String)

    def tagIfOrcOrHiveConfNotSupported(params: ConfDataForTagging): Unit = {
      val conf = params.orcConf
      val defaultValue = params.defaultValue
      val message = params.message
      val confValue = parameters.get(conf.getAttribute)
        .orElse(parameters.get(conf.getHiveConfName))
      if (confValue.isDefined && confValue.get != defaultValue) {
        logInfo(message)
      }
    }

    val orcOptions = new OrcOptions(options, sqlConf)
    orcOptions.compressionCodec match {
      case "NONE" | "SNAPPY" | "ZSTD" | "ZLIB" =>
      case c => meta.willNotWorkOnGpu(s"compression codec $c is not supported")
    }

    // hard coding the default value as it could change in future
    val supportedConf = Map(
      STRIPE_SIZE.ordinal() ->
        ConfDataForTagging(STRIPE_SIZE, 67108864L, "only 64MB stripe size is supported"),
      BUFFER_SIZE.ordinal() ->
        ConfDataForTagging(BUFFER_SIZE, 262144, "only 256KB block size is supported"),
      ROW_INDEX_STRIDE.ordinal() ->
        ConfDataForTagging(ROW_INDEX_STRIDE, 10000, "only 10,000 row index stride is supported"),
      BLOCK_PADDING.ordinal() ->
        ConfDataForTagging(BLOCK_PADDING, true, "Block padding isn't supported"))

    val unsupportedOrcWriterConfs = Set(
      DICTIONARY_KEY_SIZE_THRESHOLD,
      DIRECT_ENCODING_COLUMNS,
      BLOOM_FILTER_COLUMNS)

    def configuredValue(name: String): Option[String] = {
      Option(hadoopConf.get(name))
    }

    OrcConf.values().foreach(conf => {
      if (supportedConf.contains(conf.ordinal())) {
        tagIfOrcOrHiveConfNotSupported(supportedConf(conf.ordinal()))
      } else {
        val configuredName = Seq(conf.getAttribute, conf.getHiveConfName)
          .flatMap(Option(_))
          .find { name =>
            configuredValue(name).exists { value =>
              conf match {
                case DIRECT_ENCODING_COLUMNS => value.trim.nonEmpty
                case BLOOM_FILTER_COLUMNS => value.nonEmpty
                case _ => true
              }
            }
          }
        configuredName.foreach { name =>
          if (unsupportedOrcWriterConfs.contains(conf)) {
            meta.willNotWorkOnGpu(
              s"ORC writer option $name is not supported on GPU because the GPU writer " +
                "cannot honor explicit dictionary thresholds, per-column direct encoding, " +
                "or Bloom filters")
          } else {
            // these configurations are implementation specific and don't apply to cudf
            logInfo(s"${conf.name()} is unsupported configuration")
          }
        }
      }
    })

    if (meta.canThisBeReplaced) {
      Some(new GpuOrcFileFormat)
    } else {
      None
    }
  }
}

class GpuOrcFileFormat extends ColumnarFileFormat with Logging {
  override def toString: String = "GPU ORC"

  /**
   * Prepares a write job and returns an `ColumnarOutputWriterFactory`.  Client side job
   * preparation can be put here.  For example, user defined output committer can be configured here
   * by setting the output committer class in the conf of spark.sql.sources.outputCommitterClass.
   */
  override def prepareWrite(sparkSession: SparkSession,
                            job: Job,
                            options: Map[String, String],
                            dataSchema: StructType): ColumnarOutputWriterFactory = {

    val sqlConf = sparkSession.sessionState.conf
    val orcOptions = new OrcOptions(options, sqlConf)

    val conf = job.getConfiguration

    conf.set(MAPRED_OUTPUT_SCHEMA.getAttribute, OrcShims.getOrcSchemaString(dataSchema))

    conf.set(COMPRESS.getAttribute, orcOptions.compressionCodec)

    conf.asInstanceOf[JobConf]
      .setOutputFormat(classOf[org.apache.orc.mapred.OrcOutputFormat[OrcStruct]])

    val asyncOutputWriteEnabled = RapidsConf.ENABLE_ASYNC_OUTPUT_WRITE.get(sqlConf)
    // holdGpuBetweenBatches is on by default if asyncOutputWriteEnabled is on
    val holdGpuBetweenBatches = RapidsConf.ASYNC_QUERY_OUTPUT_WRITE_HOLD_GPU_IN_TASK.get(sqlConf)
      .getOrElse(asyncOutputWriteEnabled)
    val orcStripeSizeRows = RapidsConf.TEST_ORC_STRIPE_SIZE_ROWS.get(sqlConf)

    new ColumnarOutputWriterFactory {
      override def newInstance(path: String,
                               dataSchema: StructType,
                               context: TaskAttemptContext,
          statsTrackers: Seq[ColumnarWriteTaskStatsTracker],
                               debugOutputPath: Option[String],
        fileIO: RapidsFileIO): ColumnarOutputWriter = {
        new GpuOrcWriter(path, dataSchema, context, statsTrackers, debugOutputPath,
          holdGpuBetweenBatches, orcStripeSizeRows, asyncOutputWriteEnabled, fileIO)
      }

      override def getFileExtension(context: TaskAttemptContext): String = {
        val compressionExtension: String = {
          val name = context.getConfiguration.get(COMPRESS.getAttribute)
          OrcUtils.extensionsForCompressionCodecNames.getOrElse(name, "")
        }

        compressionExtension + ".orc"
      }

      override def partitionFlushSize(context: TaskAttemptContext): Long = {
        context.getConfiguration.getLong("orc.stripe.size", 64L * 1024L * 1024L) // 64M
      }
    }
  }
}

class GpuOrcWriter(
    override val path: String,
    dataSchema: StructType,
    context: TaskAttemptContext,
    statsTrackers: Seq[ColumnarWriteTaskStatsTracker],
    debugOutputPath: Option[String],
    holdGpuBetweenBatches: Boolean,
    orcStripeSizeRows: Option[Integer],
    useAsyncWrite: Boolean,
    fileIO: RapidsFileIO)
  extends ColumnarOutputWriter(context, dataSchema, NvtxRegistry.FILE_FORMAT_WRITE, true,
    statsTrackers, debugOutputPath, holdGpuBetweenBatches, useAsyncWrite, fileIO) {

  // Encoding-phase GPU OOMs can be retried, but cuDF also allocates for statistics after
  // writing stripes to the sink. A late OOM can still replay an advanced ORC writer, as before
  // this change, because the JNI buffer count cannot detect unflushed native state changes.
  override protected def canRetryGpuOomFromNativeWrite: Boolean = true

  private val hasTimestamps =
    dataSchema.exists(field => GpuOverrides.isOrContainsTimestamp(field.dataType))
  private val writerTimezone = GpuOrcFileFormat.writerTimezoneId

  override def transformAndClose(batch: ColumnarBatch): ColumnarBatch = {
    if (hasTimestamps) {
      GpuOrcTimezoneUtils.rebaseOrcTimestampsForWrite(batch, writerTimezone)
    } else {
      batch
    }
  }

  override val tableWriter: TableWriter = {
    val builder = SchemaUtils
      .writerOptionsFromSchema(ORCWriterOptions.builder(), dataSchema, nullable = false)
      .withMetadata(SPARK_VERSION_METADATA_KEY, SPARK_VERSION_SHORT)
      .withCompressionType(CompressionType.valueOf(OrcConf.COMPRESS.getString(conf)))
    if (hasTimestamps) {
      // Apache ORC uses the executor JVM timezone, independently of Spark's session timezone.
      builder.withWriterTimezone(writerTimezone)
    }
    orcStripeSizeRows.foreach { ss =>
      builder.withStripeSizeRows(ss)
    }
    Table.writeORCChunked(builder.build(), this)
  }
}
