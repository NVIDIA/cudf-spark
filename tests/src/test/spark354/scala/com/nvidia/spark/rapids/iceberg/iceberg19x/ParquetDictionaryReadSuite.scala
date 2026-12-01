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
{"spark":["354"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.iceberg.iceberg19x

import java.nio.ByteBuffer
import java.util.{Collections, IdentityHashMap}

import scala.collection.JavaConverters._

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.NoopMetric
import com.nvidia.spark.rapids.iceberg.ShimUtils
import com.nvidia.spark.rapids.iceberg.parquet.ParquetReadUtils
import org.apache.iceberg.expressions.Expressions
import org.apache.iceberg.parquet.GpuParquetIO
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.bytes.ByteBufferAllocator
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPageReadStore
import org.apache.iceberg.shaded.org.apache.parquet.compression.CompressionCodecFactory
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.{GpuParquetDictionaryPageReadStore, ParquetFileReader}
import org.mockito.Mockito.{mock, verify}

class ParquetDictionaryReadSuite extends ParquetMetadataReadSuiteBase {
  test("dictionary pages match native contents and are cached after decoding") {
    val data = pruningBytes(dictionary = true)
    val input = new MemoryFile(data)
    input.failOpen = true
    val options = ParquetReadOptions.builder().build()
    withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(data).getDelegate),
        options)) { reader =>
      val schema = reader.getFileMetaData.getSchema
      val predicate = Expressions.and(Expressions.equal("id", Int.box(2)),
        Expressions.equal("other", Int.box(22)))
      val factory = GpuParquetDictionaryPageReadStore.factory(input, options,
        ParquetReadUtils.filterColumns(filterSchema, schema, predicate, true))
      val block = reader.getRowGroups.get(0)
      val nativeStore: DictionaryPageReadStore = reader.getDictionaryReader(block)
      withResource(nativeStore) { expected =>
        withResource(factory.apply(block)) { actual =>
          val columns = schema.getColumns.asScala
          val first = actual.readDictionaryPage(columns.head)
          first should not be null
          val bytes = first.getBytes.toByteArray
          input.vectorReads.exists(_.size == 2) shouldBe true
          val reads = input.vectorReads.size
          columns.foreach { column =>
            val page = actual.readDictionaryPage(column)
            val nativePage = expected.readDictionaryPage(column)
            if (nativePage == null) {
              page shouldBe null
            } else {
              page.getBytes.toByteArray shouldBe nativePage.getBytes.toByteArray
              page.getDictionarySize shouldBe nativePage.getDictionarySize
              page.getEncoding shouldBe nativePage.getEncoding
            }
          }
          (actual.readDictionaryPage(columns.head) eq first) shouldBe true
          first.getBytes.toByteArray shouldBe bytes
          input.vectorReads.size shouldBe reads
        }
      }
    }
    input.opens shouldBe 0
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
            val expected: DictionaryPageReadStore = baseline.getDictionaryReader(0)
            withResource(expected) { nativeStore =>
              withResource(GpuParquetDictionaryPageReadStore.factory(input, options,
                  Collections.emptySet()).apply(reader.getRowGroups.get(0))) { actual =>
                val column = reader.getFileMetaData.getSchema.getColumns.get(0)
                actual.readDictionaryPage(column).getBytes.toByteArray shouldBe
                  nativeStore.readDictionaryPage(column).getBytes.toByteArray
              }
            }
        }
      }
      input.vectorReads.size should be >= 2
      input.opens shouldBe 0
    }
  }

  test("failed speculative dictionary reads do not poison successful or missing pages") {
    val data = pruningBytes(dictionary = true)
    val input = new MemoryFile(data)
    input.failOpen = true
    val options = ParquetReadOptions.builder().build()
    withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(data).getDelegate),
        options)) { reader =>
      val schema = reader.getFileMetaData.getSchema
      val block = reader.getRowGroups.get(0)
      val filter = Expressions.and(Expressions.equal("id", Int.box(2)),
        Expressions.equal("other", Int.box(22)))
      val factory = GpuParquetDictionaryPageReadStore.factory(input, options,
        ParquetReadUtils.filterColumns(filterSchema, schema, filter, true))
      input.rejectedOffsets = Set(block.getColumns.get(1).getStartingPos)
      withResource(factory.apply(block)) { store =>
        val first = store.readDictionaryPage(schema.getColumns.get(0))
        first should not be null
        input.vectorReads.head.size shouldBe 2
        input.vectorReads(1).size shouldBe 1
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
    val allocator = new ByteBufferAllocator {
      override def isDirect: Boolean = true
      override def allocate(size: Int): ByteBuffer = {
        val buffer = ByteBuffer.allocateDirect(size)
        allocated.put(buffer, java.lang.Boolean.TRUE)
        buffer
      }
      override def release(buffer: ByteBuffer): Unit = {
        allocated.remove(buffer) shouldBe java.lang.Boolean.TRUE
      }
    }
    val data = pruningBytes(dictionary = true)
    val input = new MemoryFile(data)
    val options = ParquetReadOptions.builder().withAllocator(allocator).build()
    withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(data).getDelegate),
        options)) { reader =>
      allocated.size shouldBe 0
      withResource(GpuParquetDictionaryPageReadStore.factory(input, options,
          Collections.emptySet()).apply(reader.getRowGroups.get(0))) { store =>
        val columns = reader.getFileMetaData.getSchema.getColumns
        val first = store.readDictionaryPage(columns.get(0))
        val bytes = first.getBytes.toByteArray
        store.readDictionaryPage(columns.get(1)) should not be null
        first.getBytes.toByteArray shouldBe bytes
        allocated.size should be > 0
      }
      allocated.size shouldBe 0
    }
    allocated.size shouldBe 0
  }

  test("Iceberg dictionary pruning batches columns and short-circuits without source streams") {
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
      actual.test(0) shouldBe expected.test(0)
      actual.test(0) shouldBe false
      input.vectorReads.exists(_.size == 2) shouldBe true
      val bloomStart = reader.getRowGroups.get(0).getColumns.asScala
        .map(_.getBloomFilterOffset).filter(_ >= 0).min
      all(input.vectorReads.flatten.map(_.getInputOffset)) should be < bloomStart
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
