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
{"spark":["350","400","411"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.iceberg.parquet

import java.io.ByteArrayOutputStream
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Paths}

import scala.collection.JavaConverters._

import com.nvidia.spark.rapids.{GpuMetric, LocalGpuMetric}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.filecache.FileCache
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import org.apache.iceberg.parquet.GpuParquetIO
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.compression.CompressionCodecFactory
import org.apache.iceberg.shaded.org.apache.parquet.format.{AesGcmV1, EncryptionAlgorithm}
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileReader
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileWriter.MAGIC
import org.apache.iceberg.shaded.org.apache.parquet.io.ParquetDecodingException
import org.mockito.Mockito.{mock, verify}
import org.scalatest.concurrent.Eventually
import org.scalatest.time.{Seconds, Span}

class ParquetFooterReadSuite extends ParquetMetadataReadSuiteBase with Eventually {
  private def awaitCachedFooter(input: IcebergInputFile): Unit = {
    eventually(timeout(Span(30, Seconds))) {
      withResource(FileCache.get.getFooter(input)) { _.isDefined shouldBe true }
    }
  }

  for ((resource, tailReads) <- Seq("disorder-read-schema.parquet" -> 1,
      "file-splits.parquet" -> 2)) {
    test(s"lazy footer uses $tailReads tail reads and no native streams for $resource") {
      val fixture = Paths.get(getClass.getResource(s"/$resource").toURI)
      val input = new MemoryFile(Files.readAllBytes(fixture))
      input.failOpen = true
      withResource(ParquetFileReader.open(
          GpuParquetIO.file(org.apache.iceberg.Files.localInput(fixture.toFile)))) { expected =>
        withResource(new GpuParquetFileReader(input,
            ParquetReadOptions.builder().build(), Map.empty)) { actual =>
          input.tailReads shouldBe 0
          val footer = actual.getFooter
          actual.getFileMetaData.getSchema shouldBe expected.getFileMetaData.getSchema
          actual.getFileMetaData.getKeyValueMetaData shouldBe
            expected.getFileMetaData.getKeyValueMetaData
          actual.getRowGroups.asScala.map(b => (b.getStartingPos, b.getRowCount)) shouldBe
            expected.getRowGroups.asScala.map(b => (b.getStartingPos, b.getRowCount))
          (0 until 5).foreach { _ => (actual.getFooter eq footer) shouldBe true }
          input.tailReads shouldBe tailReads
        }
      }
      input.opens shouldBe 0
      input.bodyReads shouldBe 0
    }
  }

  test("closing an unread reader releases its codecs without reading the file") {
    val input = new MemoryFile(parquetBytes)
    input.failOpen = true
    input.failTailRead = true
    val codecs = mock(classOf[CompressionCodecFactory])
    withResource(new GpuParquetFileReader(input,
        ParquetReadOptions.builder().withCodecFactory(codecs).build(), Map.empty)) { _ => }
    verify(codecs).release()
    input.tailReads shouldBe 0
    input.opens shouldBe 0
  }

  test("failed lazy footer reads release codecs and tail buffers") {
    val input = new MemoryFile(parquetBytes)
    input.failTailRead = true
    val codecs = mock(classOf[CompressionCodecFactory])
    intercept[ParquetDecodingException] {
      withResource(new GpuParquetFileReader(input,
          ParquetReadOptions.builder().withCodecFactory(codecs).build(), Map.empty)) {
        _.getFooter
      }
    }.getCause.getMessage shouldBe "tail read failed"
    verify(codecs).release()
    all(input.tailBuffers.map(_.getRefCount)) shouldBe 0
    input.opens shouldBe 0
  }

  test("failed footer reads can retry on the same reader and populate both caches") {
    val input = new MemoryFile(parquetBytes)
    input.failOpen = true
    input.failTailRead = true
    val misses = new LocalGpuMetric
    val metrics: Map[String, GpuMetric] = Map(GpuMetric.FILECACHE_FOOTER_MISSES -> misses)
    withResource(new GpuParquetFileReader(input,
        ParquetReadOptions.builder().build(), metrics)) { reader =>
      intercept[ParquetDecodingException] { reader.getFooter }
        .getCause.getMessage shouldBe "tail read failed"
      withResource(FileCache.get.getFooter(input)) { _.isDefined shouldBe false }
      all(input.tailBuffers.map(_.getRefCount)) shouldBe 0
      input.failTailRead = false
      val footer = reader.getFooter
      footer.getBlocks.asScala.map(_.getRowCount).sum should be > 0L
      val reads = input.tailReads
      awaitCachedFooter(input)
      input.failTailRead = true
      (reader.getFooter eq footer) shouldBe true
      input.tailReads shouldBe reads
      misses.value shouldBe 2L
    }
    input.opens shouldBe 0
  }

  test("cached bytes are reused across readers while split selection remains reader-local") {
    val data = parquetBytes
    val input = new MemoryFile(data)
    input.failOpen = true
    val hits = new LocalGpuMetric
    val misses = new LocalGpuMetric
    val hitBytes = new LocalGpuMetric
    val missBytes = new LocalGpuMetric
    val metrics: Map[String, GpuMetric] = Map(
      GpuMetric.FILECACHE_FOOTER_HITS -> hits,
      GpuMetric.FILECACHE_FOOTER_MISSES -> misses,
      GpuMetric.FILECACHE_FOOTER_HITS_SIZE -> hitBytes,
      GpuMetric.FILECACHE_FOOTER_MISSES_SIZE -> missBytes)
    val fullCount = withResource(new GpuParquetFileReader(input,
        ParquetReadOptions.builder().build(), metrics)) { _.getRowGroups.size() }
    fullCount should be > 1
    val length = ByteBuffer.wrap(data, data.length - 8, 4)
      .order(ByteOrder.LITTLE_ENDIAN).getInt
    missBytes.value shouldBe MAGIC.length + length + 8L
    awaitCachedFooter(input)
    val reads = input.tailReads
    input.failTailRead = true
    for (ranged <- Seq(true, false)) {
      val options = if (ranged) {
        ParquetReadOptions.builder().withRange(0, data.length / 2).build()
      } else {
        ParquetReadOptions.builder().build()
      }
      withResource(ParquetFileReader.open(
          GpuParquetIO.file(new MemoryFile(data).getDelegate), options)) { expected =>
        // Only the metadata filter is shared; the GPU reader owns a separate codec factory.
        val gpuOptions = ParquetReadOptions.builder()
          .withMetadataFilter(options.getMetadataFilter).build()
        withResource(new GpuParquetFileReader(input, gpuOptions, metrics)) { reader =>
          reader.getRowGroups.asScala.map(b => (b.getStartingPos, b.getRowCount)) shouldBe
            expected.getRowGroups.asScala.map(b => (b.getStartingPos, b.getRowCount))
          if (ranged) {
            reader.getRowGroups.size() should be < fullCount
          }
        }
      }
    }
    hits.value shouldBe 2L
    misses.value shouldBe 1L
    hitBytes.value shouldBe 2L * missBytes.value
    input.tailReads shouldBe reads
    eventually(timeout(Span(10, Seconds))) {
      all(input.tailBuffers.map(_.getRefCount)) shouldBe 0
    }
    input.opens shouldBe 0
  }

  test("encrypted Parquet footers are rejected") {
    val plaintextEncrypted = rewriteFooter(parquetBytes) { footer =>
      footer.setEncryption_algorithm(EncryptionAlgorithm.AES_GCM_V1(new AesGcmV1()))
    }
    withResource(new GpuParquetFileReader(new MemoryFile(plaintextEncrypted),
        ParquetReadOptions.builder().build(), Map.empty)) { reader =>
      intercept[UnsupportedOperationException] {
        reader.getFooter
      }.getMessage should include ("encrypted")
    }

    val encryptedMagic = parquetBytes.clone()
    System.arraycopy("PARE".getBytes(StandardCharsets.US_ASCII), 0,
      encryptedMagic, encryptedMagic.length - 4, 4)
    withResource(new GpuParquetFileReader(new MemoryFile(encryptedMagic),
        ParquetReadOptions.builder().build(), Map.empty)) { reader =>
      intercept[RuntimeException] {
        reader.getFooter
      }.getMessage should include ("encrypted")
    }
  }

  test("dictionary and bloom providers use vectored reads after the footer load") {
    val data = pruningBytes(dictionary = true)
    val input = new MemoryFile(data)
    input.failOpen = true
    withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(data).getDelegate))) {
      expected =>
        withResource(new GpuParquetFileReader(input,
            ParquetReadOptions.builder().build(), Map.empty)) { actual =>
          val block = actual.getRowGroups.get(0)
          val nativeBlock = expected.getRowGroups.get(0)
          withNativeDictionary(expected, nativeBlock) { nativeStore =>
            withResource(actual.getDictionaryReaders.apply(block)) { store =>
              actual.getFileMetaData.getSchema.getColumns.asScala.foreach { column =>
                val page = store.readDictionaryPage(column)
                val nativePage = nativeStore.readDictionaryPage(column)
                if (nativePage == null) page shouldBe null
                else readBytes(page.getBytes) shouldBe readBytes(nativePage.getBytes)
              }
            }
          }
          val blooms = actual.getBloomFilterReaders.apply(block)
          val nativeBlooms = expected.getBloomFilterDataReader(nativeBlock)
          var bloomCount = 0
          block.getColumns.asScala.zip(nativeBlock.getColumns.asScala).foreach {
            case (column, nativeColumn) =>
              val bloom = blooms.readBloomFilter(column)
              val nativeBloom = nativeBlooms.readBloomFilter(nativeColumn)
              if (nativeBloom == null) {
                bloom shouldBe null
              } else {
                bloomCount += 1
                val bytes = new ByteArrayOutputStream
                val nativeBytes = new ByteArrayOutputStream
                bloom.writeTo(bytes)
                nativeBloom.writeTo(nativeBytes)
                bytes.toByteArray shouldBe nativeBytes.toByteArray
              }
          }
          bloomCount should be > 0
          input.vectorReads should not be empty
        }
    }
    input.opens shouldBe 0
    input.bodyReads shouldBe 0
  }
}
