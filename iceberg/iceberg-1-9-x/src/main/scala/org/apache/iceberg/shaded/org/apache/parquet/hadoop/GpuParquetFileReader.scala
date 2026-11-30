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

package org.apache.iceberg.shaded.org.apache.parquet.hadoop

import java.util.{ArrayList, Collections, List => JList}

import scala.collection.JavaConverters._
import scala.collection.mutable

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.GpuMetric
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import com.nvidia.spark.rapids.iceberg.parquet.converter.ToIcebergShaded
import com.nvidia.spark.rapids.parquet.{HMBInputFile, ParquetFooterUtils}
import org.apache.hadoop.fs.Path
import org.apache.iceberg.Schema
import org.apache.iceberg.expressions.{Binder, Expression}
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.column.ColumnDescriptor
import org.apache.iceberg.shaded.org.apache.parquet.column.page.{DictionaryPage, DictionaryPageReadStore, PageReadStore}
import org.apache.iceberg.shaded.org.apache.parquet.column.values.bloomfilter.BloomFilter
import org.apache.iceberg.shaded.org.apache.parquet.filter2.compat.{FilterCompat, RowGroupFilter}
import org.apache.iceberg.shaded.org.apache.parquet.filter2.compat.RowGroupFilter.FilterLevel
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.{BlockMetaData, ColumnChunkMetaData, ColumnPath, FileMetaData, ParquetMetadata}
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.FileMetaData.EncryptionType
import org.apache.iceberg.shaded.org.apache.parquet.internal.column.columnindex.{ColumnIndex, OffsetIndex}
import org.apache.iceberg.shaded.org.apache.parquet.internal.filter2.columnindex.{ColumnIndexStore, RowRanges}
import org.apache.iceberg.shaded.org.apache.parquet.io.{InputFile, SeekableInputStream}
import org.apache.iceberg.shaded.org.apache.parquet.schema.MessageType

/**
 * Iceberg 1.9 metadata reader. The parent parses an in-memory cached footer; metadata needed
 * for pruning is fetched through RapidsInputFile's bounded range APIs. cuDF reads data pages.
 * This package gives access to Parquet's dictionary hook and its allocator-owned page cache.
 */
class GpuParquetFileReader private (
    inputFile: IcebergInputFile,
    filePath: Path,
    options: ParquetReadOptions,
    footerBuffer: HostMemoryBuffer,
    footerFile: InputFile,
    footerStream: SeekableInputStream)
  extends ParquetFileReader(footerFile, GpuParquetFileReader.footerOptions(options), footerStream) {

  // Reuse the parent's parsed objects, not just the shared cache of serialized footer bytes.
  private val metadata = super.getFooter
  private val fileMetadata = metadata.getFileMetaData
  private var selectedBlocks = metadata.getBlocks
  private var closed = false
  private var predicateColumns = Set.empty[ColumnPath]
  private lazy val fileLength = inputFile.getLength
  private val bloomReadAhead = new GpuParquetMetadataReader.BloomReadAhead(() => fileLength)
  private val groups = mutable.Map.empty[Long, RowGroupMetadata]
  private val blocksByColumn = metadata.getBlocks.asScala.flatMap { block =>
    block.getColumns.asScala.map(column => columnKey(column) -> block)
  }.toMap

  private def columnKey(column: ColumnChunkMetaData): (Int, Long, ColumnPath) =
    (column.getRowGroupOrdinal, column.getStartingPos, column.getPath)

  private def checkOpen(): Unit = require(!closed, "Parquet metadata reader is closed")

  private def group(block: BlockMetaData): RowGroupMetadata = {
    checkOpen()
    groups.getOrElseUpdate(block.getStartingPos, new RowGroupMetadata(block))
  }

  private def group(column: ColumnChunkMetaData): RowGroupMetadata =
    group(blocksByColumn.getOrElse(columnKey(column),
      throw new IllegalArgumentException(s"Column ${column.getPath} is not in this reader")))

  /** Hints affect batching only; columns omitted from the hint are still read on demand. */
  def setFilterColumns(
      requiredSchema: Schema,
      fileSchema: MessageType,
      filter: Expression,
      caseSensitive: Boolean): Unit = {
    val ids = Binder.boundReferences(requiredSchema.asStruct(),
      Collections.singletonList(filter), caseSensitive).asScala.toSet
    predicateColumns = fileSchema.getPaths.asScala.filter { path =>
      val id = fileSchema.getType(path: _*).getId
      id != null && ids.contains(Integer.valueOf(id.intValue()))
    }.map(path => ColumnPath.get(path: _*)).toSet
  }

  /** The GPU filter consumes one row group's dictionaries/blooms before moving to the next. */
  def releaseRowGroup(block: BlockMetaData): Unit = {
    withResource(groups.remove(block.getStartingPos)) { _ => () }
  }

  private class RowGroupMetadata(block: BlockMetaData) extends AutoCloseable {
    val reads = new GpuParquetMetadataReader(inputFile, () => fileLength, options,
      block, () => predicateColumns, bloomReadAhead)
    private var dictionaries: DictionaryPageReader = _
    private var blooms: BloomFilterReader = _
    private var released = false

    def dictionaryReader: DictionaryPageReader = {
      if (dictionaries == null) {
        dictionaries = new DictionaryPageReader(GpuParquetFileReader.this, block,
            options.getAllocator) {
          private var storeClosed = false

          override def readDictionaryPage(column: ColumnDescriptor): DictionaryPage = {
            checkOpen()
            require(!storeClosed, "Parquet dictionary reader is closed")
            super.readDictionaryPage(column)
          }

          override def close(): Unit = {
            if (!storeClosed) {
              storeClosed = true
              dictionaries = null
              super.close()
            }
          }
        }
      }
      dictionaries
    }

    def bloomReader: BloomFilterReader = {
      if (blooms == null) {
        blooms = new BloomFilterReader(GpuParquetFileReader.this, block) {
          override def readBloomFilter(column: ColumnChunkMetaData): BloomFilter = {
            checkOpen()
            require(!released, "Parquet row-group metadata is released")
            super.readBloomFilter(column)
          }
        }
      }
      blooms
    }

    override def close(): Unit = {
      released = true
      withResource(Option(dictionaries)) { _ =>
        blooms = null
        reads.clear()
      }
    }
  }

  override def getFooter: ParquetMetadata = metadata
  override def getFileMetaData: FileMetaData = fileMetadata
  override def getRowGroups: JList[BlockMetaData] = selectedBlocks
  override def getRecordCount: Long = selectedBlocks.asScala.iterator.map(_.getRowCount).sum
  override def getFile: String = inputFile.path()
  override def getPath: Path = filePath

  override def getDictionaryReader(block: BlockMetaData): DictionaryPageReader =
    group(block).dictionaryReader

  override def getDictionaryReader(index: Int): DictionaryPageReader =
    if (index < 0 || index >= selectedBlocks.size) null
    else getDictionaryReader(selectedBlocks.get(index))

  override def readDictionary(column: ColumnChunkMetaData): DictionaryPage =
    group(column).reads.readDictionary(column)

  override def getBloomFilterDataReader(block: BlockMetaData): BloomFilterReader =
    group(block).bloomReader

  override def getBloomFilterDataReader(index: Int): BloomFilterReader =
    if (index < 0 || index >= selectedBlocks.size) null
    else getBloomFilterDataReader(selectedBlocks.get(index))

  override def readBloomFilter(column: ColumnChunkMetaData): BloomFilter =
    group(column).reads.readBloomFilter(column)

  private def filterBlocks(): Unit = {
    if (fileMetadata.getEncryptionType != EncryptionType.UNENCRYPTED) {
      throw new UnsupportedOperationException("GPU Iceberg does not support encrypted Parquet")
    }
    if (FilterCompat.isFilteringRequired(options.getRecordFilter)) {
      val levels = new ArrayList[FilterLevel]()
      if (options.useStatsFilter()) levels.add(FilterLevel.STATISTICS)
      if (options.useDictionaryFilter()) levels.add(FilterLevel.DICTIONARY)
      if (options.useBloomFilter()) levels.add(FilterLevel.BLOOMFILTER)
      val selected = new ArrayList[BlockMetaData]()
      metadata.getBlocks.asScala.foreach { block =>
        try {
          selected.addAll(RowGroupFilter.filterRowGroups(levels, options.getRecordFilter,
            Collections.singletonList(block), this))
        } finally {
          releaseRowGroup(block)
        }
      }
      selectedBlocks = selected
    }
  }

  // The superclass stream contains only footer bytes, so data/index APIs must not use it.
  private def unsupported(): Nothing =
    throw new UnsupportedOperationException("GPU ParquetFileReader reads pruning metadata only")

  override def readRowGroup(index: Int): PageReadStore = unsupported()
  override def readNextRowGroup(): PageReadStore = unsupported()
  override def readFilteredRowGroup(index: Int): PageReadStore = unsupported()
  override def readFilteredRowGroup(index: Int, ranges: RowRanges): ColumnChunkPageReadStore =
    unsupported()
  override def readNextFilteredRowGroup(): PageReadStore = unsupported()
  override def readColumnIndex(column: ColumnChunkMetaData): ColumnIndex = unsupported()
  override def readOffsetIndex(column: ColumnChunkMetaData): OffsetIndex = unsupported()
  override def getColumnIndexStore(index: Int): ColumnIndexStore = unsupported()
  override def appendTo(writer: ParquetFileWriter): Unit = unsupported()
  override def skipNextRowGroup(): Boolean = unsupported()
  override def getNextDictionaryReader: DictionaryPageReadStore = unsupported()
  override def getFilteredRecordCount: Long = {
    if (options.useColumnIndexFilter() &&
        FilterCompat.isFilteringRequired(options.getRecordFilter)) {
      unsupported()
    } else {
      getRecordCount
    }
  }

  override def close(): Unit = {
    if (!closed) {
      closed = true
      withResource(footerBuffer) { _ =>
        try {
          withResource(groups.values.toVector) { _ =>
            groups.clear()
            bloomReadAhead.clear()
          }
        } finally {
          super.close() // Owns the shared codec factory and the in-memory stream.
        }
      }
    }
  }
}

object GpuParquetFileReader {
  // A constructor must not invoke the subclass's pruning methods before its fields exist.
  private def footerOptions(options: ParquetReadOptions): ParquetReadOptions =
    ParquetReadOptions.builder().copy(options).withRecordFilter(FilterCompat.NOOP).build()

  def openReader(
      inputFile: IcebergInputFile,
      filePath: Path,
      options: ParquetReadOptions,
      metrics: Map[String, GpuMetric]): ParquetFileReader = {
    val codecs = new AutoCloseable {
      override def close(): Unit = options.getCodecFactory.release()
    }
    // These owners transfer to the reader only after construction succeeds.
    val reader = closeOnExcept(codecs) { _ =>
      closeOnExcept(ParquetFooterUtils.getFooterBuffer(inputFile, metrics,
          ParquetFooterUtils.readFooterBufferFromInputFile(inputFile, filePath))) { buffer =>
        val file = ToIcebergShaded.shade(new HMBInputFile(buffer))
        closeOnExcept(file.newStream()) { stream =>
          new GpuParquetFileReader(inputFile, filePath, options, buffer, file, stream)
        }
      }
    }
    closeOnExcept(reader) { _ =>
      reader.filterBlocks()
      reader
    }
  }
}
