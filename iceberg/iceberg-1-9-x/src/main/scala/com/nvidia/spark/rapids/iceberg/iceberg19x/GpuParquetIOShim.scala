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

import java.lang.reflect.{Constructor, Field, InvocationTargetException}
import java.util.{ArrayList, Collections, HashMap, List => JList}
import java.util.zip.CRC32

import scala.collection.JavaConverters._

import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.GpuMetric
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import com.nvidia.spark.rapids.iceberg.parquet.converter.ToIcebergShaded
import com.nvidia.spark.rapids.parquet.{HMBInputFile, ParquetFooterUtils}
import org.apache.hadoop.fs.Path
import org.apache.iceberg.parquet.GpuParquetIO
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.bytes.ReusingByteBufferAllocator
import org.apache.iceberg.shaded.org.apache.parquet.column.ColumnDescriptor
import org.apache.iceberg.shaded.org.apache.parquet.format.converter.ParquetMetadataConverter
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileReader
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.{BlockMetaData, ColumnPath}

/** Caches 1.9.x footers read through PerfIO, retaining native streams for dictionaries. */
object GpuParquetIOShim {
  // Iceberg 1.9 lacks the InputFile + parsed metadata constructor available in 1.10.
  // Bypass its constructors, which otherwise read the footer or require a Hadoop filesystem.
  // Initialize the same state here, confined to the Parquet version bundled with Iceberg 1.9.
  private val readerConstructor = {
    val factoryClass = Class.forName("sun.reflect.ReflectionFactory")
    val factory = factoryClass.getMethod("getReflectionFactory").invoke(null)
    factoryClass.getMethod("newConstructorForSerialization",
      classOf[Class[_]], classOf[Constructor[_]])
      .invoke(factory, classOf[ParquetFileReader], classOf[Object].getDeclaredConstructor())
      .asInstanceOf[Constructor[ParquetFileReader]]
  }

  private def readerField(name: String): Field = {
    val field = classOf[ParquetFileReader].getDeclaredField(name)
    field.setAccessible(true)
    field
  }

  private val fileField = readerField("file")
  private val streamField = readerField("f")
  private val optionsField = readerField("options")
  private val converterField = readerField("converter")
  private val footerField = readerField("footer")
  private val fileMetaDataField = readerField("fileMetaData")
  private val fileDecryptorField = readerField("fileDecryptor")
  private val pathsField = readerField("paths")
  private val crcField = readerField("crc")
  private val crcAllocatorField = readerField("crcAllocator")
  private val blocksField = readerField("blocks")
  private val blockCacheFields = Seq(readerField("blockIndexStores"), readerField("blockRowRanges"))
  private val filterRowGroups = {
    val method = classOf[ParquetFileReader].getDeclaredMethod("filterRowGroups", classOf[JList[_]])
    method.setAccessible(true)
    method
  }

  def openReader(
      inputFile: IcebergInputFile,
      filePath: Path,
      options: ParquetReadOptions,
      metrics: Map[String, GpuMetric]): ParquetFileReader = {
    // The cache-miss helper fetches the footer through PerfIO's readTail API. Parsing below
    // only accesses those host bytes; it never seeks or reads a native Iceberg footer stream.
    val metadata = withResource(ParquetFooterUtils.getFooterBuffer(inputFile, metrics,
        ParquetFooterUtils.readFooterBufferFromInputFile(inputFile, filePath))) { buffer =>
      val footerFile = ToIcebergShaded.shade(new HMBInputFile(buffer))
      withResource(footerFile.newStream()) { footerStream =>
        ParquetFileReader.readFooter(footerFile, options, footerStream)
      }
    }
    val reader = readerConstructor.newInstance()
    // close() requires options even if initialization fails before a stream is attached.
    optionsField.set(reader, options)
    closeOnExcept(reader) { _ =>
      val realFile = GpuParquetIO.file(inputFile.getDelegate)
      fileField.set(reader, realFile)
      converterField.set(reader, new ParquetMetadataConverter(options))
      footerField.set(reader, metadata)
      val fileMetaData = metadata.getFileMetaData
      fileMetaDataField.set(reader, fileMetaData)
      val decryptor = fileMetaData.getFileDecryptor
      if (decryptor != null && !decryptor.plaintextFile()) {
        fileDecryptorField.set(reader, decryptor)
      }
      val paths = new HashMap[ColumnPath, ColumnDescriptor]()
      fileMetaData.getSchema.getColumns.asScala.foreach { column =>
        paths.put(ColumnPath.get(column.getPath: _*), column)
      }
      pathsField.set(reader, paths)
      if (options.usePageChecksumVerification()) {
        crcField.set(reader, new CRC32())
        closeOnExcept(ReusingByteBufferAllocator.strict(options.getAllocator)) { allocator =>
          crcAllocatorField.set(reader, allocator)
        }
      }
      closeOnExcept(realFile.newStream()) { stream =>
        streamField.set(reader, stream)
      }
      // Split filtering already ran when parsing the footer. Apply dictionary/statistics/bloom
      // filters once, using the real stream and original options, as the native constructor does.
      val blocks = try {
        filterRowGroups.invoke(reader, metadata.getBlocks).asInstanceOf[JList[BlockMetaData]]
      } catch {
        case e: InvocationTargetException => throw e.getCause
      }
      blocksField.set(reader, blocks)
      blockCacheFields.foreach { field =>
        field.set(reader, new ArrayList[AnyRef](Collections.nCopies(blocks.size(), null)))
      }
      // currentBlock, currentRowGroup and nextDictionaryReader retain their zero/null defaults.
      reader
    }
  }
}
