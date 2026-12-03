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

import java.nio.ByteBuffer
import java.util.IdentityHashMap

import scala.collection.JavaConverters._

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.NoopMetric
import com.nvidia.spark.rapids.iceberg.ShimUtils
import org.apache.iceberg.expressions.Expressions
import org.apache.iceberg.parquet.GpuParquetIO
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.bytes.ByteBufferAllocator
import org.apache.iceberg.shaded.org.apache.parquet.compression.CompressionCodecFactory
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileReader
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.CompressionCodecName
import org.mockito.Mockito.{mock, verify}

class ParquetDictionaryReadSuite extends ParquetMetadataReadSuiteBase {
  for (codec <- Seq(CompressionCodecName.UNCOMPRESSED, CompressionCodecName.SNAPPY,
      CompressionCodecName.GZIP)) {
    test(s"dictionary pages match native contents and are cached for $codec") {
      val data = pruningBytes(dictionary = true, codec = codec)
      val input = new MemoryFile(data)
      input.failOpen = true
      val options = ParquetReadOptions.builder().build()
      withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(data).getDelegate),
          options)) { reader =>
        val schema = reader.getFileMetaData.getSchema
        val factory = GpuParquetDictionaryPageReadStore.factory(input, options)
        val block = reader.getRowGroups.get(0)
        withNativeDictionary(reader, block) { expected =>
          withResource(factory.apply(block)) { actual =>
            val columns = schema.getColumns.asScala
            val first = actual.readDictionaryPage(columns.head)
            first should not be null
            val bytes = readBytes(first.getBytes)
            input.vectorReads.size shouldBe 1
            columns.foreach { column =>
              val page = actual.readDictionaryPage(column)
              val nativePage = expected.readDictionaryPage(column)
              if (nativePage == null) {
                page shouldBe null
              } else {
                readBytes(page.getBytes) shouldBe readBytes(nativePage.getBytes)
                page.getDictionarySize shouldBe nativePage.getDictionarySize
                page.getEncoding shouldBe nativePage.getEncoding
              }
            }
            val reads = input.vectorReads.size
            (actual.readDictionaryPage(columns.head) eq first) shouldBe true
            readBytes(first.getBytes) shouldBe bytes
            input.vectorReads.size shouldBe reads
          }
        }
      }
      input.opens shouldBe 0
    }
  }

  for (dictionarySpan <- Seq(0, 1)) {
    test(s"dictionary reads discover headers and payloads with footer span $dictionarySpan") {
      val original = pruningBytes(dictionary = true, rows = 20000, distinct = 2000)
      val modified = rewriteFooter(original) { footer =>
        footer.getRow_groups.asScala.foreach(_.getColumns.asScala.foreach { column =>
          val meta = column.getMeta_data
          if (meta.isSetDictionary_page_offset) {
            meta.setData_page_offset(meta.getDictionary_page_offset + dictionarySpan)
          }
        })
      }
      val input = new MemoryFile(modified)
      input.failOpen = true
      val options = ParquetReadOptions.builder().build()
      withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(modified).getDelegate),
          options)) { reader =>
        val baselineFile = GpuParquetIO.file(new MemoryFile(original).getDelegate)
        withResource(ParquetFileReader.open(baselineFile)) {
          baseline =>
            withNativeDictionary(baseline, baseline.getRowGroups.get(0)) { nativeStore =>
              withResource(GpuParquetDictionaryPageReadStore.factory(input, options)
                  .apply(reader.getRowGroups.get(0))) { actual =>
                val column = reader.getFileMetaData.getSchema.getColumns.get(0)
                readBytes(actual.readDictionaryPage(column).getBytes) shouldBe
                  readBytes(nativeStore.readDictionaryPage(column).getBytes)
              }
            }
        }
      }
      input.vectorReads.size should be >= 2
      input.opens shouldBe 0
    }
  }

  test("failed dictionary reads can retry without poisoning other or missing columns") {
    val data = pruningBytes(dictionary = true)
    val input = new MemoryFile(data)
    input.failOpen = true
    val options = ParquetReadOptions.builder().build()
    withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(data).getDelegate),
        options)) { reader =>
      val schema = reader.getFileMetaData.getSchema
      val block = reader.getRowGroups.get(0)
      val factory = GpuParquetDictionaryPageReadStore.factory(input, options)
      input.rejectedOffsets = Set(block.getColumns.get(1).getStartingPos)
      withResource(factory.apply(block)) { store =>
        val first = store.readDictionaryPage(schema.getColumns.get(0))
        first should not be null
        input.vectorReads.size shouldBe 1
        intercept[Exception] { store.readDictionaryPage(schema.getColumns.get(1)) }
        input.rejectedOffsets = Set.empty
        store.readDictionaryPage(schema.getColumns.get(1)) should not be null
        (store.readDictionaryPage(schema.getColumns.get(0)) eq first) shouldBe true
        input.failVectorRead = true
        (0 until 2).foreach { _ =>
          store.readDictionaryPage(schema.getColumns.get(2)) shouldBe null
        }
      }
    }
    input.opens shouldBe 0
  }

  test("dictionary store owns decoded buffers through reuse and releases them on close") {
    val allocated = new IdentityHashMap[ByteBuffer, java.lang.Boolean]()
    var failFirstRelease = false
    val allocator = new ByteBufferAllocator {
      override def isDirect: Boolean = true
      override def allocate(size: Int): ByteBuffer = {
        val buffer = ByteBuffer.allocateDirect(size)
        allocated.put(buffer, java.lang.Boolean.TRUE)
        buffer
      }
      override def release(buffer: ByteBuffer): Unit = {
        allocated.remove(buffer) shouldBe java.lang.Boolean.TRUE
        if (failFirstRelease) {
          failFirstRelease = false
          throw new IllegalStateException("release failed")
        }
      }
    }
    val data = pruningBytes(dictionary = true)
    val input = new MemoryFile(data)
    val options = ParquetReadOptions.builder().withAllocator(allocator).build()
    withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(data).getDelegate),
        options)) { reader =>
      allocated.size shouldBe 0
      withResource(GpuParquetDictionaryPageReadStore.factory(input, options)
          .apply(reader.getRowGroups.get(0))) { store =>
        val columns = reader.getFileMetaData.getSchema.getColumns
        val first = store.readDictionaryPage(columns.get(0))
        val bytes = readBytes(first.getBytes)
        store.readDictionaryPage(columns.get(1)) should not be null
        readBytes(first.getBytes) shouldBe bytes
        allocated.size shouldBe 2
      }
      allocated.size shouldBe 0
      // Verify a failing release on one buffer still releases the remaining buffers.
      failFirstRelease = true
      intercept[IllegalStateException] {
        withResource(GpuParquetDictionaryPageReadStore.factory(input, options)
            .apply(reader.getRowGroups.get(0))) { store =>
          val columns = reader.getFileMetaData.getSchema.getColumns
          store.readDictionaryPage(columns.get(0)) should not be null
          store.readDictionaryPage(columns.get(1)) should not be null
          allocated.size shouldBe 2
        }
      }.getMessage shouldBe "release failed"
      allocated.size shouldBe 0
    }
    allocated.size shouldBe 0
  }

  test("Iceberg dictionary pruning short-circuits AND without reading unused columns") {
    val data = pruningBytes(dictionary = true)
    val input = new MemoryFile(data)
    input.failOpen = true
    val options = ParquetReadOptions.builder().build()
    withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(data).getDelegate),
        options)) { reader =>
      val schema = reader.getFileMetaData.getSchema
      val rejected = ShimUtils.rowGroupFilter(reader, input, options, filterSchema, schema,
        Expressions.equal("id", Int.box(-1)), true, NoopMetric)
      rejected.test(0) shouldBe false
      input.vectorReads shouldBe empty
      val filter = Expressions.and(Expressions.equal("ID", Int.box(3)),
        Expressions.equal("OTHER", Int.box(23)))
      val actual = ShimUtils.rowGroupFilter(reader, input, options, filterSchema, schema,
        filter, false, NoopMetric)
      val expected = ShimUtils.rowGroupFilter(
        reader, filterSchema, schema, filter, false, NoopMetric)
      val result = actual.test(0)
      result shouldBe expected.test(0)
      result shouldBe false
      // Only the first rejecting column's dictionary is read; the second column is skipped.
      input.vectorReads.size shouldBe 1
      input.vectorReads.head.size shouldBe 1
      val bloomStart = reader.getRowGroups.get(0).getColumns.asScala
        .map(_.getBloomFilterOffset).filter(_ >= 0).min
      all(input.vectorReads.flatten.map(_.getInputOffset)) should be < bloomStart
    }
    input.opens shouldBe 0
  }

  test("Iceberg dictionary pruning skips dictionary reads for fallback columns") {
    val data = pruningBytes(dictionary = true, rows = 100, distinct = 5, bloomNDV = 100)
    val input = new MemoryFile(data)
    input.failOpen = true
    val options = ParquetReadOptions.builder().build()
    withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(data).getDelegate),
        options)) { reader =>
      val schema = reader.getFileMetaData.getSchema
      val filter = Expressions.and(Expressions.equal("id", Int.box(2)),
        Expressions.equal("bloom_only", Int.box(43)))
      val predicate = ShimUtils.rowGroupFilter(reader, input, options, filterSchema, schema,
        filter, true, NoopMetric)
      predicate.test(0) shouldBe false
      // id is read for dictionary check; bloom_only has no dictionary, so only bloom is read.
      val idCol = reader.getRowGroups.get(0).getColumns.get(0)
      val bloomCol = reader.getRowGroups.get(0).getColumns.get(2)
      input.vectorReads.flatten.map(_.getInputOffset) should not contain bloomCol.getStartingPos
      input.vectorReads.flatten.map(_.getInputOffset) should contain (idCol.getStartingPos)
    }
    input.opens shouldBe 0
  }

  test("dictionary vector read failures release the file reader's codecs") {
    val data = pruningBytes(dictionary = true)
    val input = new MemoryFile(data)
    input.failVectorRead = true
    val codecs = mock(classOf[CompressionCodecFactory])
    val options = ParquetReadOptions.builder().withCodecFactory(codecs).build()
    val failure = intercept[Exception] {
      withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(data).getDelegate),
          options)) { reader =>
        val filter = ShimUtils.rowGroupFilter(reader, input, options, filterSchema,
          reader.getFileMetaData.getSchema, Expressions.equal("id", Int.box(2)), true, NoopMetric)
        filter.test(0)
      }
    }
    Iterator.iterate[Throwable](failure)(_.getCause).takeWhile(_ != null)
      .exists(_.getMessage == "vector read failed") shouldBe true
    verify(codecs).release()
  }
}
