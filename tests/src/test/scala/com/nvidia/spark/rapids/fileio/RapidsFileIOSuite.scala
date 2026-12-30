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

package com.nvidia.spark.rapids.fileio

import java.io.{File, NotSerializableException, ObjectOutputStream}
import java.net.URI
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.Files
import java.util.{List => JList, Map => JMap, OptionalLong}
import java.util.concurrent.{CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.{AtomicInteger, AtomicReference}

import scala.collection.JavaConverters._
import scala.reflect.ClassTag

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{RapidsConf, SparkQueryCompareTestSuite}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.fileio.hadoop.HadoopFileIO
import com.nvidia.spark.rapids.jni.fileio.{RapidsFileIO, RapidsInputFile, RapidsOutputFile, SeekableInputStream}
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.apache.commons.lang3.SerializationUtils
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.{FileStatus, FileSystem, FSDataInputStream, Path, RawLocalFileSystem}
import org.apache.parquet.hadoop.ParquetFileWriter.MAGIC
import org.scalatest.concurrent.Eventually._
import org.scalatest.time.{Seconds, Span}

import org.apache.spark.{SparkConf, TaskContext}
import org.apache.spark.serializer.KryoSerializer
import org.apache.spark.sql.internal.SQLConf

/** Records which locations Spark opened and can serve a remote URI from a local test file. */
class RecordingFileIO(val options: JMap[String, String]) extends RapidsFileIO {
  @transient private lazy val local = new HadoopFileIO(new Configuration())

  private def record(operation: String, value: String): Unit = {
    Option(options.get("recordDir")).foreach { dir =>
      Files.write(new File(dir, operation).toPath, value.getBytes(UTF_8))
    }
  }

  private def location(path: String, operation: String): String = {
    record(operation, path)
    Option(options.get("target")).getOrElse(path)
  }

  override def newInputFile(path: String): RapidsInputFile = {
    val target = location(path, "read")
    val delegate = local.newInputFile(target)
    new RapidsInputFile {
      override def path(): String = delegate.path()
      override def getLength: Long = delegate.getLength
      override def getLastModificationTime: OptionalLong = delegate.getLastModificationTime
      override def open(): SeekableInputStream = {
        record("data-read", path)
        delegate.open()
      }
      override def readTail(length: Long, output: HostMemoryBuffer): Unit = {
        record("footer-read", path)
        delegate.readTail(length, output)
      }
      override def readVectored(output: HostMemoryBuffer, copyRanges: JList[CopyRange]): Unit = {
        record("data-read", path)
        delegate.readVectored(output, copyRanges)
      }
    }
  }

  override def newOutputFile(path: String): RapidsOutputFile =
    local.newOutputFile(location(path, "write"))

  override def close(): Unit = {
    Option(options.get("recordDir")).foreach { dir =>
      val suffix = Option(TaskContext.get()).map(_.taskAttemptId().toString).getOrElse("driver")
      Files.write(new File(dir, s"closed-$suffix").toPath, suffix.getBytes(UTF_8))
    }
  }
}

/** Fails if serialized, constructed on the driver, or constructed more than once per task. */
class TaskConstructedNonSerializableFileIO(options: JMap[String, String])
    extends RecordingFileIO(options) {
  require(TaskContext.get() != null, "The write must construct FileIO inside a task")
  Files.createFile(new File(options.get("recordDir"),
    s"constructed-${TaskContext.get().taskAttemptId()}").toPath)

  private def writeObject(out: ObjectOutputStream): Unit =
    throw new NotSerializableException("Write jobs must serialize FileIOConfig, not RapidsFileIO")
}

/** Serves the test nameservice from disk using the filesystem configured on the Hadoop job. */
class LocalTestHdfs extends RawLocalFileSystem {
  override def getUri: URI = URI.create("hdfs://test-nn")
}

class MetadataOnlyTestHdfs extends LocalTestHdfs {
  override def open(path: Path, bufferSize: Int): FSDataInputStream =
    throw new AssertionError(s"Expected RapidsFileIO to open $path")
}

class NoFileStatusTestHdfs extends LocalTestHdfs {
  override def getFileStatus(f: Path): FileStatus =
    throw new AssertionError(s"Expected known file length without getFileStatus for $f")
}

class RapidsFileIOSuite extends SparkQueryCompareTestSuite {
  private val prefix = "spark.cudf.sql.fileio."
  private val legacyPrefix = "spark.rapids.sql.fileio."
  private val recording = classOf[RecordingFileIO].getName

  private def shipWithKryo[T: ClassTag](value: T): T = {
    val ser = new KryoSerializer(new SparkConf()).newInstance()
    ser.deserialize[T](ser.serialize(value))
  }

  test("a direct implementation receives a snapshot of its original string options") {
    val conf = new SQLConf()
    conf.setConfString(prefix + "impl", recording)
    conf.setConfString(prefix + "Mixed.Key", "  01 TRUE  ")
    conf.setConfString(prefix + "empty", "")
    conf.setConfString("spark.sql.other.key", "unrelated")
    val rapidsConf = new RapidsConf(conf)
    val config = rapidsConf.fileIOConfig
    conf.setConfString(prefix + "Mixed.Key", "changed")
    assert(rapidsConf.fileIOConfig eq config)

    for (shipped <- Seq(config, SerializationUtils.clone(config), shipWithKryo(config))) {
      val options = shipped.load(new Configuration()).asInstanceOf[RecordingFileIO].options
      assert(options.asScala.toMap == Map("Mixed.Key" -> "  01 TRUE  ", "empty" -> ""))
      intercept[UnsupportedOperationException] { options.put("new", "value") }
    }
  }

  test("legacy spark.rapids.sql.fileio.* options work and canonical spark.cudf.* wins") {
    val legacyOnly = new SQLConf()
    legacyOnly.setConfString(legacyPrefix + "impl", recording)
    legacyOnly.setConfString(legacyPrefix + "key1", "legacy1")
    for (cfg <- Seq(new RapidsConf(legacyOnly).fileIOConfig, RapidsConf.fileIOConfig(legacyOnly))) {
      val opts = cfg.load(new Configuration()).asInstanceOf[RecordingFileIO].options.asScala.toMap
      assert(opts == Map("key1" -> "legacy1"))
    }

    val both = new SQLConf()
    both.setConfString(legacyPrefix + "impl", "missing.LegacyClass")
    both.setConfString(prefix + "impl", recording)
    both.setConfString(legacyPrefix + "key1", "legacy1")
    both.setConfString(prefix + "key1", "canonical1")
    both.setConfString(legacyPrefix + "key2", "legacy2")
    for (cfg <- Seq(new RapidsConf(both).fileIOConfig, RapidsConf.fileIOConfig(both))) {
      val opts = cfg.load(new Configuration()).asInstanceOf[RecordingFileIO].options.asScala.toMap
      assert(opts == Map("key1" -> "canonical1", "key2" -> "legacy2"))
    }
  }

  test("RapidsConf.fileIOConfig reads SQLConf without copying all settings") {
    val conf = new SQLConf() {
      override def getAllConfs: Map[String, String] =
        throw new AssertionError("fileIOConfig(SQLConf) must not call getAllConfs")
    }
    conf.setConfString("spark.sql.other.key", "unrelated")
    assert(RapidsConf.fileIOConfig(conf).load(new Configuration()).isInstanceOf[HadoopFileIO])

    conf.setConfString(prefix + "impl", "HadoopFileIO")
    assert(RapidsConf.fileIOConfig(conf).load(new Configuration()).isInstanceOf[HadoopFileIO])

    conf.setConfString(prefix + "impl", recording)
    conf.setConfString(prefix + "Mixed.Key", "  01 TRUE  ")
    conf.setConfString(prefix + "empty", "")
    val direct = RapidsConf.fileIOConfig(conf)
    conf.setConfString(prefix + "Mixed.Key", "changed")
    val options = direct.load(new Configuration()).asInstanceOf[RecordingFileIO].options
    assert(options.asScala.toMap == Map("Mixed.Key" -> "  01 TRUE  ", "empty" -> ""))

    conf.setConfString(prefix + "impl", "ResolvingRapidsFileIO")
    conf.setConfString(prefix + "s3.impl", recording)
    conf.setConfString(prefix + "s3.key1", "S3")
    val resolving = RapidsConf.fileIOConfig(conf).load(new Configuration())
      .asInstanceOf[ResolvingRapidsFileIO]
    val s3 = resolving.delegateFor(new Path("s3://bucket/a")).asInstanceOf[RecordingFileIO]
    assert(s3.options.asScala.toMap == Map("key1" -> "S3"))
  }

  test("the resolver scopes each delegate and uses the job's Hadoop fallback") {
    withTempPath { root =>
      Files.createDirectories(root.toPath)
      val conf = new SQLConf()
      conf.setConfString(prefix + "impl", "ResolvingRapidsFileIO")
      conf.setConfString(prefix + "key1", "root")
      conf.setConfString(prefix + "s3.impl", recording)
      conf.setConfString(prefix + "s3.key1", " S3 ")
      conf.setConfString(prefix + "s3.client.impl", " custom.Client ")
      conf.setConfString(prefix + "s3.empty", "")
      conf.setConfString(prefix + "s3a.option", "no selector")
      conf.setConfString(prefix + "s3.target", new File(root, "object").toURI.toString)
      conf.setConfString(prefix + "s3.recordDir", root.getPath)
      conf.setConfString(prefix + "gs.impl", recording)
      conf.setConfString(prefix + "gs.key1", "GCS")
      conf.setConfString(prefix + "custom.io.impl", recording)
      conf.setConfString(prefix + "custom.io.endpoint", "https://custom")
      conf.setConfString(prefix + "custom.io.client.impl", "nested.opt")

      val hadoop = new Configuration()
      FileSystem.setDefaultUri(hadoop, "s3://default-bucket")
      hadoop.setClass("fs.hdfs.impl", classOf[LocalTestHdfs], classOf[FileSystem])
      hadoop.setBoolean("fs.hdfs.impl.disable.cache", true)
      val io = new RapidsConf(conf).fileIOConfig.load(hadoop).asInstanceOf[ResolvingRapidsFileIO]
      val s3 = io.delegateFor(new Path("s3://bucket/a")).asInstanceOf[RecordingFileIO]
      assert(s3.options.asScala.toMap == Map("key1" -> " S3 ", "client.impl" -> " custom.Client ",
        "empty" -> "", "recordDir" -> root.getPath,
        "target" -> new File(root, "object").toURI.toString))
      assert(io.delegateFor(new Path("S3://another-bucket/b")) eq s3)
      val gs = io.delegateFor(new Path("gs://bucket/c")).asInstanceOf[RecordingFileIO]
      assert(gs.options.asScala.toMap == Map("key1" -> "GCS"))
      val dotted = io.delegateFor(new Path("custom.io://bucket/d")).asInstanceOf[RecordingFileIO]
      assert(dotted.options.asScala.toMap ==
        Map("endpoint" -> "https://custom", "client.impl" -> "nested.opt"))
      val fallback = io.delegateFor(new Path("hdfs://nn/a"))
      assert(fallback.isInstanceOf[HadoopFileIO])
      assert(io.delegateFor(new Path("s3a://bucket/a")) eq fallback)

      withResource(io.newOutputFile("S3://bucket/a").create())(_.write(42))
      assert(new String(Files.readAllBytes(new File(root, "write").toPath), UTF_8) ==
        "S3://bucket/a")
      withResource(io.newInputFile(new Path("/b")).open())(in => assert(in.read() == 42))
      assert(new String(Files.readAllBytes(new File(root, "read").toPath), UTF_8) ==
        "s3://default-bucket/b")

      val hdfsFile = new Path("hdfs", "test-nn", new File(root, "fallback").getAbsolutePath)
      withResource(io.newOutputFile(hdfsFile).create())(_.write(7))
      withResource(io.newInputFile(hdfsFile.toString).open())(in => assert(in.read() == 7))
    }
  }

  test("the registered default and explicit HadoopFileIO use the job configuration") {
    val conf = new SQLConf()
    val name = classOf[HadoopFileIO].getName
    assert(RapidsConf.FILE_IO_IMPL.get(conf) == name)
    withTempPath { root =>
      Files.createDirectories(root.toPath)
      val hadoop = new Configuration(false)
      hadoop.set("fs.hdfs.impl", classOf[LocalTestHdfs].getName)
      hadoop.setBoolean("fs.hdfs.impl.disable.cache", true)
      for (setting <- Seq(None, Some(name), Some("HadoopFileIO"))) {
        setting.foreach(conf.setConfString(prefix + "impl", _))
        val io = new RapidsConf(conf).fileIOConfig.load(hadoop)
        assert(io.isInstanceOf[HadoopFileIO])
        val file = new Path("hdfs", "test-nn", new File(root, setting.toString).getPath)
        withResource(io.newOutputFile(file).create())(_.write(7))
        withResource(io.newInputFile(file).open())(in => assert(in.read() == 7))
      }
    }
  }

  test("known-length newInputFile avoids getFileStatus on HadoopFileIO and ResolvingRapidsFileIO") {
    val hadoop = new Configuration(false)
    hadoop.setClass("fs.hdfs.impl", classOf[NoFileStatusTestHdfs], classOf[FileSystem])
    hadoop.setBoolean("fs.hdfs.impl.disable.cache", true)
    val path = new Path("hdfs://test-nn/known-length.parquet")
    val hadoopIO = new HadoopFileIO(hadoop)
    assert(hadoopIO.newInputFile(path, 1234L).getLength == 1234L)
    val resolver = new ResolvingRapidsFileIO(Map.empty[String, String].asJava, hadoop)
    assert(resolver.newInputFile(path, 5678L).getLength == 5678L)
    val customResolver = new ResolvingRapidsFileIO(Map("hdfs.impl" -> recording).asJava, hadoop)
    for (io <- Seq[RapidsFileIO](hadoopIO, resolver, customResolver)) {
      val err = intercept[IllegalArgumentException] { io.newInputFile(path, -1L) }
      assert(err.getMessage.contains("File length must be non-negative: -1"))
    }
  }

  test("each resolver retains its own Hadoop fallback configuration") {
    withTempPath { root =>
      Files.createDirectories(root.toPath)
      val hadoop = new Configuration(false)
      FileSystem.setDefaultUri(hadoop, "hdfs://test-nn")
      hadoop.setClass("fs.hdfs.impl", classOf[LocalTestHdfs], classOf[FileSystem])
      hadoop.setBoolean("fs.hdfs.impl.disable.cache", true)
      val readable = new ResolvingRapidsFileIO(Map.empty[String, String].asJava, hadoop)
      val metadataConf = new Configuration(hadoop)
      metadataConf.setClass("fs.hdfs.impl", classOf[MetadataOnlyTestHdfs], classOf[FileSystem])
      val metadataOnly = new ResolvingRapidsFileIO(Map.empty[String, String].asJava, metadataConf)
      val file = new File(root, "fallback").getAbsolutePath
      withResource(readable.newOutputFile(file).create())(_.write(42))

      withResource(readable.newInputFile(file).open())(in => assert(in.read() == 42))
      intercept[AssertionError] { withResource(metadataOnly.newInputFile(file).open())(_.read()) }
    }
  }

  test("the resolver snapshots options and reuses delegates per scheme") {
    val options = new java.util.HashMap[String, String]()
    options.put("s3.impl", recording)
    options.put("s3.option", "  original  ")
    val resolver = new ResolvingRapidsFileIO(options, new Configuration())
    options.put("s3.option", "changed")
    val first = resolver.delegateFor(new Path("s3://bucket/object")).asInstanceOf[RecordingFileIO]
    assert(resolver.delegateFor(new Path("s3://other/key")) eq first)
    assert(first.options.asScala.toMap == Map("option" -> "  original  "))
    assert(resolver.delegateFor(new Path("file:///fallback")).isInstanceOf[HadoopFileIO])
  }

  test("invalid explicit implementations identify the setting that selected them") {
    val conf = new SQLConf()
    conf.setConfString(prefix + "impl", "missing.TestFileIO")
    val missingErr = intercept[IllegalArgumentException] { new RapidsConf(conf).fileIOConfig }
    assert(missingErr.getMessage.contains(prefix + "impl=missing.TestFileIO"))
    assert(missingErr.getMessage.contains("class not found"))
    assert(missingErr.getCause.isInstanceOf[ClassNotFoundException])

    for (name <- Seq(classOf[String].getName, classOf[FileIOWithoutMapConstructor].getName,
        classOf[AbstractTestFileIO].getName, RapidsFileIOSuite.nonPublicClassName)) {
      conf.setConfString(prefix + "impl", name)
      val error = intercept[IllegalArgumentException] { new RapidsConf(conf).fileIOConfig }
      assert(error.getMessage.contains(prefix + "impl=" + name))
    }

    conf.setConfString(prefix + "impl", classOf[ResolvingRapidsFileIO].getName)
    for (selector <- Seq("s3.impl", "custom.io.impl")) {
      val routeConf = new SQLConf()
      routeConf.setConfString(prefix + "impl", classOf[ResolvingRapidsFileIO].getName)
      for (name <- Seq("missing.TestFileIO", classOf[String].getName,
          classOf[FileIOWithoutMapConstructor].getName, classOf[AbstractTestFileIO].getName)) {
        routeConf.setConfString(prefix + selector, name)
        val error = intercept[IllegalArgumentException] {
          new RapidsConf(routeConf).fileIOConfig
        }
        assert(error.getMessage.contains(prefix + selector + "=" + name))
      }
    }

    for (selector <- Seq(".impl", "..a.impl", "a..impl")) {
      val badConf = new SQLConf()
      badConf.setConfString(prefix + "impl", classOf[ResolvingRapidsFileIO].getName)
      badConf.setConfString(prefix + selector, recording)
      val error = intercept[IllegalArgumentException] { new RapidsConf(badConf).fileIOConfig }
      assert(error.getMessage.contains("Invalid scheme in " + prefix + selector))
    }
  }

  test("the resolver normalizes scheme keys to lowercase and rejects case conflicts") {
    val conf = new SQLConf()
    conf.setConfString(prefix + "impl", "ResolvingRapidsFileIO")
    conf.setConfString(prefix + "S3.impl", recording)
    conf.setConfString(prefix + "S3.Mixed.Key", "value")
    conf.setConfString(prefix + "Custom.IO.impl", recording)
    conf.setConfString(prefix + "Custom.IO.opt", "dotted")
    val resolver = new RapidsConf(conf).fileIOConfig
      .load(new Configuration()).asInstanceOf[ResolvingRapidsFileIO]
    val s3 = resolver.delegateFor(new Path("s3://bucket/object")).asInstanceOf[RecordingFileIO]
    assert(s3.options.asScala.toMap == Map("Mixed.Key" -> "value"))
    val custom = resolver.delegateFor(new Path("custom.io://bucket/object"))
      .asInstanceOf[RecordingFileIO]
    assert(custom.options.asScala.toMap == Map("opt" -> "dotted"))

    val conflict1 = new SQLConf()
    conflict1.setConfString(prefix + "impl", "ResolvingRapidsFileIO")
    conflict1.setConfString(prefix + "S3.impl", recording)
    conflict1.setConfString(prefix + "s3.other", "conflict")
    val err1 = intercept[IllegalArgumentException] { new RapidsConf(conflict1).fileIOConfig }
    assert(err1.getMessage.contains("s3") && err1.getMessage.contains("S3"))

    val conflict2 = new SQLConf()
    conflict2.setConfString(prefix + "impl", "ResolvingRapidsFileIO")
    conflict2.setConfString(prefix + "Custom.IO.impl", recording)
    conflict2.setConfString(prefix + "custom.io.other", "conflict")
    val err2 = intercept[IllegalArgumentException] { new RapidsConf(conflict2).fileIOConfig }
    assert(err2.getMessage.contains("Custom.IO") && err2.getMessage.contains("custom.io"))
  }

  test("corrupt Parquet footer length fails bounds check before allocating") {
    withTempPath { root =>
      Files.createDirectories(root.toPath)
      val fileIO = new HadoopFileIO(new Configuration())
      for ((name, footerLen) <- Seq(
          ("oversized.parquet", Int.MaxValue - 16),
          ("negative.parquet", -16))) {
        val file = new File(root, name)
        val bytes = ByteBuffer.allocate(32).order(ByteOrder.LITTLE_ENDIAN)
        bytes.put(MAGIC)
        bytes.position(32 - 8)
        bytes.putInt(footerLen)
        bytes.put(MAGIC)
        Files.write(file.toPath, bytes.array())
        val path = new Path(file.toURI)
        val err = intercept[RuntimeException] {
          ParquetColumnarInputFile.readFooterBufferFromInputFile(fileIO.newInputFile(path), path)
        }
        assert(err.getMessage.contains("corrupted file"), s"footerLen=$footerLen")
      }
    }
  }

  test("Parquet footer rejects too-short, bad-magic, and encrypted PARE files") {
    withTempPath { root =>
      Files.createDirectories(root.toPath)
      val fileIO = new HadoopFileIO(new Configuration())

      def writeAndRead(name: String, content: Array[Byte]): RuntimeException = {
        val file = new File(root, name)
        Files.write(file.toPath, content)
        val path = new Path(file.toURI)
        intercept[RuntimeException] {
          ParquetColumnarInputFile.readFooterBufferFromInputFile(fileIO.newInputFile(path), path)
        }
      }

      val tooShort = writeAndRead("short.parquet", Array.fill[Byte](8)(0))
      assert(tooShort.getMessage.contains("too small length"))

      val badMagic = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN)
      badMagic.put(MAGIC)
      badMagic.position(16 - 4)
      badMagic.put("NOPE".getBytes("US-ASCII"))
      val badMagicErr = writeAndRead("badmagic.parquet", badMagic.array())
      assert(badMagicErr.getMessage.contains("Expected magic number"))

      val encrypted = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN)
      encrypted.put("PARE".getBytes("US-ASCII"))
      encrypted.position(16 - 4)
      encrypted.put("PARE".getBytes("US-ASCII"))
      val encryptedErr = writeAndRead("encrypted.parquet", encrypted.array())
      assert(encryptedErr.getMessage.contains("does not support reading encrypted Parquet files"))
    }
  }

  test("Parquet footer larger than the prefetch size reads the missing prefix separately") {
    withTempPath { root =>
      val data = new File(root, "data")
      withCpuSparkSession(spark =>
        spark.range(0, 100, 1, 1).selectExpr("id", "cast(id as string) as s")
          .write.parquet(data.getPath))
      val file = data.listFiles().filter(_.getName.endsWith(".parquet")).head
      val path = new Path(file.toURI)
      val bytes = Files.readAllBytes(file.toPath)
      val footerLen = ByteBuffer.wrap(bytes, bytes.length - 8, 4)
        .order(ByteOrder.LITTLE_ENDIAN).getInt
      val expected = MAGIC ++ bytes.takeRight(footerLen + 8)
      val fileIO = new HadoopFileIO(new Configuration())
      for (prefetch <- Seq(0L, 8L, footerLen.toLong, bytes.length.toLong)) {
        withResource(ParquetColumnarInputFile.readFooterBufferFromInputFile(
            fileIO.newInputFile(path), path, prefetch)) { buf =>
          val actual = new Array[Byte](buf.getLength.toInt)
          buf.getBytes(actual, 0, 0, actual.length)
          assert(actual.sameElements(expected), s"prefetch=$prefetch")
        }
      }
    }
  }

  test("unfiltered and hybrid Parquet scans read both footer and data via custom FileIO") {
    withTempPath { root =>
      Files.createDirectories(root.toPath)
      val expectedDir = new File(root, "expected")
      val decoyDir = new File(root, "decoy")
      withCpuSparkSession { spark =>
        spark.range(0, 12, 1, 1).write.parquet(expectedDir.getPath)
        spark.range(100, 112, 1, 1).write.parquet(decoyDir.getPath)
      }
      val expectedPart = expectedDir.listFiles().find(_.getName.endsWith(".parquet")).get
      val decoyPart = decoyDir.listFiles().find(_.getName.endsWith(".parquet")).get
      // Remove any Hadoop .crc sidecar so NativeFileRangeReader.canRead(file:) returns true.
      decoyDir.listFiles().filter(_.getName.endsWith(".crc")).foreach(_.delete())

      // 1) Unfiltered Parquet scan over MetadataOnlyTestHdfs forbids Hadoop opens completely.
      val hdfsLocation = new Path("hdfs", "test-nn", expectedPart.getAbsolutePath).toString
      for ((readerType, hybrid) <- Seq(
          ("PERFILE", "false"), ("MULTITHREADED", "false"),
          ("PERFILE", "true"), ("MULTITHREADED", "true"))) {
        val markerDir = new File(root, s"hdfs-$readerType-$hybrid")
        Files.createDirectories(markerDir.toPath)
        val conf = new SparkConf()
          .set(prefix + "impl", "ResolvingRapidsFileIO")
          .set(prefix + "hdfs.impl", recording)
          .set(prefix + "hdfs.target", expectedPart.toURI.toString)
          .set(prefix + "hdfs.recordDir", markerDir.getPath)
          .set("spark.rapids.sql.format.parquet.reader.type", readerType)
          .set("spark.rapids.sql.format.parquet.reader.hybridScan.enabled", hybrid)
        val rows = withGpuSparkSession(spark => spark.read.format("parquet").schema("id BIGINT")
          .option("fs.hdfs.impl", classOf[MetadataOnlyTestHdfs].getName)
          .option("fs.hdfs.impl.disable.cache", "true")
          .load(hdfsLocation).collect().map(_.getLong(0)).sorted.toSeq, conf)
        assert(rows == (0L until 12L), s"$readerType hybrid=$hybrid")
        assert(new File(markerDir, "footer-read").isFile, s"$readerType hybrid=$hybrid")
        assert(new File(markerDir, "data-read").isFile, s"$readerType hybrid=$hybrid")
        assert(markerDir.listFiles().exists(_.getName.startsWith("closed-")),
          s"$readerType hybrid=$hybrid")
      }

      // 2) Hybrid scan on local file: URI without .crc must not bypass custom FileIO (including a
      // HadoopFileIO subclass) via KvikIO.
      for (readerType <- Seq("PERFILE", "MULTITHREADED")) {
        val markerDir = new File(root, s"local-hybrid-$readerType")
        Files.createDirectories(markerDir.toPath)
        val conf = new SparkConf()
          .set(prefix + "impl", recording)
          .set(prefix + "target", expectedPart.toURI.toString)
          .set(prefix + "recordDir", markerDir.getPath)
          .set("spark.rapids.sql.format.parquet.reader.type", readerType)
          .set("spark.rapids.sql.format.parquet.reader.hybridScan.enabled", "true")
        val rows = withGpuSparkSession(spark => spark.read.parquet(decoyPart.toURI.toString)
          .collect().map(_.getLong(0)).sorted.toSeq, conf)
        assert(rows == (0L until 12L), s"local hybrid $readerType bypassed custom FileIO")
        assert(new File(markerDir, "footer-read").isFile, readerType)
        assert(new File(markerDir, "data-read").isFile, readerType)
        assert(markerDir.listFiles().exists(_.getName.startsWith("closed-")), readerType)

        val subclassConf = new SparkConf()
          .set(prefix + "impl", classOf[RedirectingHadoopFileIO].getName)
          .set(prefix + "target", expectedPart.toURI.toString)
          .set("spark.rapids.sql.format.parquet.reader.type", readerType)
          .set("spark.rapids.sql.format.parquet.reader.hybridScan.enabled", "true")
        val subclassRows = withGpuSparkSession(spark => spark.read.parquet(decoyPart.toURI.toString)
          .collect().map(_.getLong(0)).sorted.toSeq, subclassConf)
        assert(subclassRows == (0L until 12L),
          s"local hybrid $readerType bypassed HadoopFileIO subclass")
      }
    }
  }

  test("the resolver closes delegates constructed concurrently with close()") {
    val entered = new CountDownLatch(1)
    val release = new CountDownLatch(1)
    val started = new CountDownLatch(2)
    val createdCount = new AtomicInteger(0)
    val closedCount = new AtomicInteger(0)
    BlockingCloseableFileIO.entered = entered
    BlockingCloseableFileIO.release = release
    BlockingCloseableFileIO.createdCount = createdCount
    BlockingCloseableFileIO.closedCount = closedCount

    val options = new java.util.HashMap[String, String]()
    options.put("s3.impl", classOf[BlockingCloseableFileIO].getName)
    val resolver = new ResolvingRapidsFileIO(options, new Configuration())
    val worker1Error = new AtomicReference[Throwable]()
    val worker2Error = new AtomicReference[Throwable]()
    val closerError = new AtomicReference[Throwable]()
    val worker1 = new Thread(() => {
      try {
        resolver.delegateFor(new Path("s3://bucket/object-1"))
      } catch {
        case t: Throwable => worker1Error.set(t)
      }
    })
    val worker2 = new Thread(() => {
      try {
        started.countDown()
        resolver.delegateFor(new Path("s3://bucket/object-2"))
      } catch {
        case t: Throwable => worker2Error.set(t)
      }
    })
    val closer = new Thread(() => {
      try {
        started.countDown()
        resolver.close()
      } catch {
        case t: Throwable => closerError.set(t)
      }
    })
    worker1.start()
    try {
      assert(entered.await(10, TimeUnit.SECONDS))
      // Start a second concurrent reader and close() while worker1 holds the resolver monitor.
      worker2.start()
      closer.start()
      assert(started.await(10, TimeUnit.SECONDS))
      eventually(timeout(Span(10, Seconds))) {
        assert(worker2.getState == Thread.State.BLOCKED)
        assert(closer.getState == Thread.State.BLOCKED)
      }
      assert(closedCount.get() == 0)
      release.countDown()
      worker1.join(10000)
      worker2.join(10000)
      closer.join(10000)
      assert(!worker1.isAlive && !worker2.isAlive && !closer.isAlive)
      assert(worker1Error.get() == null)
      assert(closerError.get() == null)
      assert(worker2Error.get() == null || worker2Error.get().isInstanceOf[IllegalStateException])
      assert(createdCount.get() == 1)
      assert(closedCount.get() == 1)
      intercept[IllegalStateException] { resolver.delegateFor(new Path("s3://bucket/object-3")) }
      // A second close() must not double-close the delegate.
      resolver.close()
      assert(closedCount.get() == 1)
    } finally {
      release.countDown()
      worker1.join(5000)
      worker2.join(5000)
      closer.join(5000)
    }
  }

  test("the resolver closes all delegates when close() throws the same exception instance") {
    val sharedError = new java.io.IOException("shared close failure")
    val closedCount = new AtomicInteger(0)
    SharedErrorCloseFileIO.sharedError = sharedError
    SharedErrorCloseFileIO.closedCount = closedCount

    val options = new java.util.HashMap[String, String]()
    for (scheme <- Seq("s3", "gs", "custom.io")) {
      options.put(scheme + ".impl", classOf[SharedErrorCloseFileIO].getName)
      options.put(scheme + ".route", scheme)
    }
    val resolver = new ResolvingRapidsFileIO(options, new Configuration())
    for (uri <- Seq("s3://b/1", "gs://b/2", "custom.io://b/3")) {
      resolver.delegateFor(new Path(uri))
    }
    val thrown = intercept[java.io.IOException] { resolver.close() }
    assert(thrown eq sharedError)
    assert(thrown.getSuppressed.isEmpty)
    assert(closedCount.get() == 3)
  }

  for (format <- Seq("parquet", "orc")) {
    test(s"filtered $format scans use the configured FileIO") {
      withTempPath { data =>
        withCpuSparkSession(spark =>
          spark.range(0, 12, 1, 1).write.format(format).save(data.getPath))
        val part = data.listFiles().find(_.getName.endsWith("." + format)).get
        val location = new Path("hdfs", "test-nn", part.getAbsolutePath).toString
        val conf = new SparkConf().set(prefix + "impl", "ResolvingRapidsFileIO")
          .set(prefix + "hdfs.impl", recording).set(prefix + "hdfs.target", part.toURI.toString)
          .set(prefix + "hdfs.recordDir", data.getPath)
        // Parquet dictionary pruning still opens the file through Hadoop.
        val fileSystem = if (format == "parquet") {
          classOf[LocalTestHdfs]
        } else {
          classOf[MetadataOnlyTestHdfs]
        }
        val rows = withGpuSparkSession(spark => spark.read.format(format).schema("id BIGINT")
          .option("fs.hdfs.impl", fileSystem.getName)
          .option("fs.hdfs.impl.disable.cache", "true")
          .load(location).where("id >= 5 AND id < 8").collect(), conf)
        assert(rows.map(_.getLong(0)).toSeq == Seq(5L, 6L, 7L))
        assert(new File(data, "read").isFile)
        assert(new File(data, "data-read").isFile)
        assert(data.listFiles().exists(_.getName.startsWith("closed-")))
      }
    }

    test(s"a $format write broadcasts FileIOConfig, constructs once per task, and closes on end") {
      withTempPath { root =>
        Files.createDirectories(root.toPath)
        val conf = new SparkConf()
          .set(prefix + "impl", classOf[TaskConstructedNonSerializableFileIO].getName)
          .set(prefix + "recordDir", root.getPath)
        val data = new File(root, "data").getPath
        withGpuSparkSession(spark => spark.range(0, 12, 1, 2).write
          .option("maxRecordsPerFile", "3").format(format).save(data), conf)
        val constructed = root.listFiles().filter(_.getName.startsWith("constructed-"))
        assert(constructed.length == 2)
        val closed = root.listFiles().filter(_.getName.startsWith("closed-"))
        assert(closed.length == 2)
        val writtenFiles = new File(data).listFiles().filter(_.getName.endsWith("." + format))
        assert(writtenFiles.length == 4)
        assert(new File(root, "write").isFile)
        val actual = withCpuSparkSession(spark =>
          spark.read.format(format).load(data).collect().map(_.getLong(0)).sorted.toSeq)
        assert(actual == (0L until 12L))
      }
    }

    test(s"a partitioned $format write constructs FileIO lazily once per task and closes on end") {
      withTempPath { root =>
        Files.createDirectories(root.toPath)
        val conf = new SparkConf()
          .set(prefix + "impl", classOf[TaskConstructedNonSerializableFileIO].getName)
          .set(prefix + "recordDir", root.getPath)
        val data = new File(root, "data").getPath
        withGpuSparkSession(spark =>
          spark.range(0, 12, 1, 2)
            .selectExpr("id", "cast(id % 3 as int) as p")
            .write.partitionBy("p").format(format).save(data), conf)
        val constructed = root.listFiles().filter(_.getName.startsWith("constructed-"))
        assert(constructed.length == 2)
        val closed = root.listFiles().filter(_.getName.startsWith("closed-"))
        assert(closed.length == 2)
        val partDirs = new File(data).listFiles().filter(_.getName.startsWith("p="))
        assert(partDirs.length == 3)
        assert(new File(root, "write").isFile)
        val actual = withCpuSparkSession(spark =>
          spark.read.format(format).load(data)
            .collect().map(r => (r.getLong(0), r.getInt(1))).sorted.toSeq)
        assert(actual == (0L until 12L).map(i => (i, (i % 3).toInt)))
      }
    }

    test(s"a $format write closes FileIO before commitTask so close failure aborts cleanly") {
      withTempPath { root =>
        Files.createDirectories(root.toPath)
        val data = new File(root, "data")
        val conf = new SparkConf()
          .set(prefix + "impl", classOf[FailingCloseWriteFileIO].getName)
          .set(prefix + "recordDir", root.getPath)
          .set("spark.hadoop.mapreduce.fileoutputcommitter.algorithm.version", "2")
        intercept[Exception] {
          withGpuSparkSession(spark =>
            spark.range(0, 12, 1, 1).write.format(format).save(data.getPath), conf)
        }
        val closed = root.listFiles().filter(_.getName.startsWith("closed-"))
        assert(closed.length == 1)
        val committed = Option(data.listFiles()).getOrElse(Array.empty)
          .filter(_.getName.endsWith("." + format))
        assert(committed.isEmpty,
          s"Expected aborted job to leave no committed .$format files, found: " +
            committed.map(_.getName).mkString(", "))
      }
    }

    test(s"GPU $format writes and both reader factories use the configured FileIO") {
      withTempPath { root =>
        Files.createDirectories(root.toPath)
        val data = new File(root, "data").getAbsolutePath
        val conf = new SparkConf()
        if (format == "parquet") {
          conf.set(prefix + "impl", recording).set(prefix + "recordDir", root.getPath)
        } else {
          conf.set(prefix + "impl", "ResolvingRapidsFileIO")
            .set(prefix + "file.impl", recording).set(prefix + "file.recordDir", root.getPath)
        }
        withGpuSparkSession(spark => spark.range(0, 12, 1, 2).write.format(format).save(data), conf)
        assert(new File(root, "write").isFile)
        val expected = withCpuSparkSession(spark =>
          spark.read.format(format).load(data).collect().map(_.getLong(0)).sorted.toSeq)
        for (reader <- Seq("PERFILE", "MULTITHREADED")) {
          val readMarker = new File(root, "read").toPath
          val dataReadMarker = new File(root, "data-read").toPath
          Files.deleteIfExists(readMarker)
          Files.deleteIfExists(dataReadMarker)
          conf.set(s"spark.rapids.sql.format.$format.reader.type", reader)
          val actual = withGpuSparkSession(spark =>
            spark.read.format(format).load(data).collect().map(_.getLong(0)).sorted.toSeq, conf)
          assert(actual == expected)
          assert(Files.exists(readMarker), reader)
          assert(Files.exists(dataReadMarker), reader)
        }
      }
    }
  }
}

object RapidsFileIOSuite {
  private class NonPublicTestFileIO(options: JMap[String, String]) extends RecordingFileIO(options)
  val nonPublicClassName: String = classOf[NonPublicTestFileIO].getName
}

class FileIOWithoutMapConstructor extends RecordingFileIO(Map.empty[String, String].asJava)

abstract class AbstractTestFileIO(options: JMap[String, String]) extends RecordingFileIO(options)

class RedirectingHadoopFileIO(options: JMap[String, String])
    extends HadoopFileIO(new Configuration()) {
  private val target = new Path(options.get("target"))

  override def newInputFile(path: Path): RapidsInputFile = super.newInputFile(target)

  override def newInputFile(path: Path, length: Long): RapidsInputFile = super.newInputFile(target)
}

object BlockingCloseableFileIO {
  @volatile var entered: CountDownLatch = _
  @volatile var release: CountDownLatch = _
  @volatile var createdCount: AtomicInteger = _
  @volatile var closedCount: AtomicInteger = _
}

class BlockingCloseableFileIO(options: JMap[String, String])
    extends RecordingFileIO(options) {
  BlockingCloseableFileIO.createdCount.incrementAndGet()
  BlockingCloseableFileIO.entered.countDown()
  assert(BlockingCloseableFileIO.release.await(10, TimeUnit.SECONDS))

  override def equals(other: Any): Boolean = other match {
    case that: BlockingCloseableFileIO => this.options == that.options
    case _ => false
  }

  override def hashCode(): Int = options.hashCode()

  override def close(): Unit = {
    BlockingCloseableFileIO.closedCount.incrementAndGet()
  }
}

object SharedErrorCloseFileIO {
  @volatile var sharedError: java.io.IOException = _
  @volatile var closedCount: AtomicInteger = _
}

class SharedErrorCloseFileIO(options: JMap[String, String]) extends RecordingFileIO(options) {
  override def close(): Unit = {
    SharedErrorCloseFileIO.closedCount.incrementAndGet()
    throw SharedErrorCloseFileIO.sharedError
  }
}

class FailingCloseWriteFileIO(options: JMap[String, String]) extends RecordingFileIO(options) {
  override def close(): Unit = {
    super.close()
    throw new java.io.IOException("Simulated FileIO close failure")
  }
}
