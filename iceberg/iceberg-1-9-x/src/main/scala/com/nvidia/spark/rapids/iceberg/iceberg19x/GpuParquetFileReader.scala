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

package com.nvidia.spark.rapids.iceberg.iceberg19x

import java.lang.reflect.{Constructor, Field}
import java.util.{ArrayList, List => JList}

import scala.collection.JavaConverters._

import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.GpuMetric
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import com.nvidia.spark.rapids.iceberg.parquet.converter.ToIcebergShaded
import com.nvidia.spark.rapids.parquet.{HMBInputFile, ParquetFooterUtils}
import org.apache.hadoop.fs.Path
import org.apache.iceberg.parquet.GpuParquetIO
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.filter2.compat.{FilterCompat, RowGroupFilter}
import org.apache.iceberg.shaded.org.apache.parquet.filter2.compat.RowGroupFilter.FilterLevel
import org.apache.iceberg.shaded.org.apache.parquet.format.converter.ParquetMetadataConverter
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileReader
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.{BlockMetaData, FileMetaData, ParquetMetadata}
import org.apache.iceberg.shaded.org.apache.parquet.io.{InputFile, SeekableInputStream}

/**
 * Iceberg 1.9 metadata reader used by GPU scans. cuDF reads data pages; this reader supplies
 * cached footer metadata and Parquet's native dictionary and bloom-filter readers for pruning.
 * The factory bypasses the superclass constructor because every 1.9 constructor performs I/O.
 */
private[iceberg19x] class GpuParquetFileReader
    extends ParquetFileReader(null: InputFile, null: ParquetReadOptions,
      null: SeekableInputStream) {
  private var metadata: ParquetMetadata = _
  private var rowGroups: JList[BlockMetaData] = _

  override def getFooter: ParquetMetadata = metadata

  override def getFileMetaData: FileMetaData = getFooter.getFileMetaData

  override def getRowGroups: JList[BlockMetaData] = rowGroups

  override def getRecordCount: Long = getRowGroups.asScala.iterator.map(_.getRowCount).sum
}

object GpuParquetFileReader {
  // No no-I/O superclass constructor exists in the Parquet version bundled with Iceberg 1.9.
  // Only allocate here; metadata is owned by the subclass, not injected into Parquet fields.
  private val readerConstructor = {
    val factoryClass = Class.forName("sun.reflect.ReflectionFactory")
    val factory = factoryClass.getMethod("getReflectionFactory").invoke(null)
    factoryClass.getMethod("newConstructorForSerialization",
      classOf[Class[_]], classOf[Constructor[_]])
      .invoke(factory, classOf[GpuParquetFileReader], classOf[Object].getDeclaredConstructor())
      .asInstanceOf[Constructor[GpuParquetFileReader]]
  }

  private def readerField(name: String): Field = {
    val field = classOf[ParquetFileReader].getDeclaredField(name)
    field.setAccessible(true)
    field
  }

  // Initialize native dictionary/bloom I/O only. Page-reader state stays unused in GPU scans.
  private val streamField = readerField("f")
  private val optionsField = readerField("options")
  private val converterField = readerField("converter")
  private val fileDecryptorField = readerField("fileDecryptor")

  def openReader(
      inputFile: IcebergInputFile,
      filePath: Path,
      options: ParquetReadOptions,
      metrics: Map[String, GpuMetric]): ParquetFileReader = {
    // Cache misses use PerfIO readTail. Footer parsing accesses only the fetched host bytes.
    val metadata = withResource(ParquetFooterUtils.getFooterBuffer(inputFile, metrics,
        ParquetFooterUtils.readFooterBufferFromInputFile(inputFile, filePath))) { buffer =>
      val footerFile = ToIcebergShaded.shade(new HMBInputFile(buffer))
      withResource(footerFile.newStream()) { footerStream =>
        ParquetFileReader.readFooter(footerFile, options, footerStream)
      }
    }
    val reader = readerConstructor.newInstance()
    // close() needs options even when initialization fails before a stream is attached.
    optionsField.set(reader, options)
    closeOnExcept(reader) { _ =>
      reader.metadata = metadata
      reader.rowGroups = metadata.getBlocks
      converterField.set(reader, new ParquetMetadataConverter(options))
      val decryptor = metadata.getFileMetaData.getFileDecryptor
      if (decryptor != null && !decryptor.plaintextFile()) {
        fileDecryptorField.set(reader, decryptor)
      }
      closeOnExcept(GpuParquetIO.file(inputFile.getDelegate).newStream()) { stream =>
        streamField.set(reader, stream)
      }
      if (FilterCompat.isFilteringRequired(options.getRecordFilter)) {
        val levels = new ArrayList[FilterLevel]()
        if (options.useStatsFilter()) levels.add(FilterLevel.STATISTICS)
        if (options.useDictionaryFilter()) levels.add(FilterLevel.DICTIONARY)
        if (options.useBloomFilter()) levels.add(FilterLevel.BLOOMFILTER)
        reader.rowGroups = RowGroupFilter.filterRowGroups(
          levels, options.getRecordFilter, metadata.getBlocks, reader)
      }
      reader
    }
  }
}
