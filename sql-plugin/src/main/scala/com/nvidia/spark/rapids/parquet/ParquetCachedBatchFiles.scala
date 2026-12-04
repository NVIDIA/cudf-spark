/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.nvidia.spark.rapids.parquet

import java.io.{ByteArrayOutputStream, InputStream, IOException}
import java.nio.ByteBuffer
import java.nio.charset.StandardCharsets

import scala.collection.JavaConverters._
import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{GpuBatchUtils, HostAlloc, SpillableHostBuffer, SpillPriorities}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.withRetryNoSplit
import org.apache.hadoop.conf.Configuration
import org.apache.parquet.{HadoopReadOptions, ParquetReadOptions}
import org.apache.parquet.bytes.BytesUtils
import org.apache.parquet.format.converter.ParquetMetadataConverter
import org.apache.parquet.hadoop.ParquetFileReader
import org.apache.parquet.hadoop.metadata.{BlockMetaData, FileMetaData, ParquetMetadata}
import org.apache.parquet.io.{DelegatingSeekableInputStream, InputFile, SeekableInputStream}
import org.apache.parquet.schema.MessageType

import org.apache.spark.sql.types.StructType

/** Parquet framing over encoded cache data, with explicit ownership of native buffers. */
private[rapids] object ParquetCachedBatchFiles {
  private val Magic = "PAR1".getBytes(StandardCharsets.US_ASCII)

  /** Borrowed encoded bytes; callers keep all backing storage alive through iteration. */
  trait EncodedSource extends AutoCloseable {
    override def close(): Unit = {}
    def length: Long
    def readFully(offset: Long, destination: Array[Byte], start: Int, count: Int): Unit
  }

  private def checkRange(offset: Long, count: Long, size: Long): Unit = {
    require(offset >= 0 && count >= 0 && offset <= size && count <= size - offset,
      s"Invalid encoded range offset=$offset count=$count size=$size")
  }

  def fromBytes(bytes: Array[Byte]): EncodedSource = new EncodedSource {
    override val length: Long = bytes.length
    override def readFully(offset: Long, destination: Array[Byte], start: Int,
        count: Int): Unit = {
      checkRange(offset, count, length)
      checkRange(start, count, destination.length)
      System.arraycopy(bytes, offset.toInt, destination, start, count)
    }
  }

  /**
   * Borrows spillable regions, but owns one cached materialization; the caller must close this
   * source before closing the regions. Disk materializations are currently not retained by
   * SpillableHostBufferHandle, so immediately releasing each read would reload a whole callback
   * region for every column chunk (and footer read). Retain at most one whole callback region,
   * not one cache record or byte range. Evict before loading another region, even for seeks.
   *
   * This keeps native memory live between reads and may pin a resident region against spilling.
   * Revisit/remove this cache when spill handles support retained unspills or range-aware reads.
   */
  def fromSpillableRegions(regions: Seq[(SpillableHostBuffer, Long)]): EncodedSource = {
    val entries = regions.filter(_._2 != 0).map { case (buffer, used) =>
      require(used > 0 && used <= buffer.length, "Invalid spillable region used length")
      (buffer, used)
    }.toVector
    val starts = entries.scanLeft(0L) { case (offset, (_, used)) =>
      Math.addExact(offset, used)
    }
    new EncodedSource {
      private var cached: Option[HostMemoryBuffer] = None
      private var cachedIndex = -1
      private var closed = false

      private def releaseCached(): Unit = {
        val previous = cached
        cached = None
        cachedIndex = -1
        previous.foreach(buffer => withResource(buffer)(_ => ()))
      }

      override def close(): Unit = {
        closed = true
        releaseCached()
      }

      override val length: Long = starts.last
      override def readFully(offset: Long, destination: Array[Byte], start: Int,
          count: Int): Unit = {
        require(!closed, "Reading a closed encoded source")
        closeOnExcept(this) { _ =>
          copyRange(offset, destination, start, count)
        }
      }

      private def copyRange(offset: Long, destination: Array[Byte], start: Int,
          count: Int): Unit = {
        checkRange(offset, count, length)
        checkRange(start, count, destination.length)
        var sourceOffset = offset
        var destinationOffset = start
        var remaining = count
        var index = 0
        while (remaining > 0) {
          while (starts(index + 1) <= sourceOffset) {
            index += 1
          }
          val withinRegion = sourceOffset - starts(index)
          val amount = math.min(remaining.toLong, entries(index)._2 - withinRegion).toInt
          if (cachedIndex != index) {
            releaseCached()
            cached = Some(withRetryNoSplit {
              entries(index)._1.getDataHostBuffer()
            })
            cachedIndex = index
          }
          cached.get.getBytes(destination, destinationOffset, withinRegion, amount)
          sourceOffset += amount
          destinationOffset += amount
          remaining -= amount
        }
      }
    }
  }

  private[parquet] def inputFile(source: EncodedSource): InputFile = new InputFile {
    override def getLength: Long = source.length
    override def newStream(): SeekableInputStream = {
      var position = 0L
      val input = new InputStream {
        override def read(): Int = {
          val one = new Array[Byte](1)
          if (read(one, 0, 1) < 0) -1 else one(0) & 0xff
        }

        override def read(bytes: Array[Byte], start: Int, count: Int): Int = {
          checkRange(start, count, bytes.length)
          if (count == 0) {
            0
          } else if (position == source.length) {
            -1
          } else {
            val amount = math.min(count.toLong, source.length - position).toInt
            source.readFully(position, bytes, start, amount)
            position += amount
            amount
          }
        }
      }
      new DelegatingSeekableInputStream(input) {
        override def getPos: Long = position
        override def seek(offset: Long): Unit = {
          checkRange(offset, 0, source.length)
          position = offset
        }
      }
    }
  }

  private lazy val footerReadOptions: ParquetReadOptions =
    HadoopReadOptions.builder(new Configuration(false))
      .withMetadataFilter(ParquetMetadataConverter.NO_FILTER).build()

  def readFooter(source: EncodedSource): ParquetMetadata = {
    // The three-argument readFooter overload is not public in Parquet 1.12 (Spark 3.3).
    // open with explicit options avoids default Hadoop resource loading on every version.
    withResource(ParquetFileReader.open(inputFile(source), footerReadOptions))(_.getFooter)
  }

  // Call only after Parquet has validated the footer and its length.
  private def footerStart(source: EncodedSource): Long = {
    val trailer = new Array[Byte](4)
    source.readFully(source.length - 8, trailer, 0, trailer.length)
    val footerLength = ByteBuffer.wrap(trailer).order(java.nio.ByteOrder.LITTLE_ENDIAN).getInt
    source.length - 8 - footerLength
  }

  private def footerWithTrailer(metadata: ParquetMetadata,
      blocks: Seq[BlockMetaData]): Array[Byte] = {
    val output = new ByteArrayOutputStream()
    GpuParquetUtils.writeFooter(output, metadata.getFileMetaData, blocks)
    val footerLength = output.size()
    BytesUtils.writeIntLittleEndian(output, footerLength)
    output.write(Magic)
    output.toByteArray
  }

  /**
   * Adapt the scan's column-range copy/offset rewrite without re-encoding any values.
   * Keep dictionary pages inside each chunk using the same offsets as the scan.
   */
  private def layout(block: BlockMetaData, startPosition: Long,
      footerStart: Long): (BlockMetaData, Vector[(Long, Int)]) = {
    val ranges = block.getColumns.asScala.map { column =>
      val start = column.getStartingPos
      val bytes = column.getTotalSize
      checkRange(start, bytes, footerStart)
      require(start >= Magic.length && bytes <= Int.MaxValue, "Invalid column chunk extent")
      val end = Math.addExact(start, bytes)
      require(column.getFirstDataPageOffset >= start && column.getFirstDataPageOffset < end,
        "First data page falls outside its column chunk")
      require(column.getDictionaryPageOffset <= 0 ||
        (column.getDictionaryPageOffset >= start && column.getDictionaryPageOffset < end),
        "Dictionary page falls outside its column chunk")
      (start, bytes.toInt)
    }.toVector
    (GpuParquetUtils.relocateBlock(block, startPosition), ranges)
  }

  /**
   * Each next() copies only one independently valid row-group file into its own Java array.
   * This iterator borrows source storage, does not close it, and never collects all records.
   * The writer's row-group byte target is soft; records retain the existing Java array limit.
   */
  def split(source: EncodedSource): Iterator[ParquetCachedBatch] = {
    val metadata = readFooter(source)
    val dataEnd = footerStart(source)
    metadata.getBlocks.asScala.iterator.map { original =>
      require(original.getRowCount >= 0 && original.getRowCount <= Int.MaxValue,
        "A row group exceeds the cached-record row limit")
      val (rewritten, ranges) = layout(original, Magic.length, dataEnd)
      val tail = footerWithTrailer(metadata, Seq(rewritten))
      val bodySize = ranges.foldLeft(0L) { case (size, (_, bytes)) =>
        Math.addExact(size, bytes.toLong)
      }
      val size = Math.addExact(bodySize, Magic.length.toLong + tail.length)
      if (size > Int.MaxValue) {
        throw new IOException(s"Indivisible Parquet row group needs $size bytes; " +
          s"maximum Java array length is ${Int.MaxValue}")
      }
      val output = new Array[Byte](size.toInt)
      System.arraycopy(Magic, 0, output, 0, Magic.length)
      var position = Magic.length
      ranges.foreach { case (offset, bytes) =>
        source.readFully(offset, output, position, bytes)
        position += bytes
      }
      System.arraycopy(tail, 0, output, position, tail.length)
      ParquetCachedBatch(original.getRowCount.toInt, output)
    }
  }

  case class FileInfo(rows: Int, encodedBytes: Int, estimatedDecodedBytes: Long,
      metadata: ParquetMetadata, footerStart: Long, selectedSchema: MessageType) {
    def parquetSchema: MessageType =
      metadata.getFileMetaData.getSchema
    def rowGroups: Int = metadata.getBlocks.size
  }

  /** Parquet uncompressed bytes and schema-based GPU estimates are hints, not memory caps. */
  def describe(batch: ParquetCachedBatch, schema: StructType): FileInfo = {
    require(batch.numRows >= 0, "Cached row count must be nonnegative")
    val source = fromBytes(batch.buffer)
    val metadata = readFooter(source)
    val rows = metadata.getBlocks.asScala.foldLeft(0L) { (total, block) =>
      require(block.getRowCount >= 0, "Parquet row count must be nonnegative")
      Math.addExact(total, block.getRowCount)
    }
    require(rows == batch.numRows, "Cached rows differ from Parquet footer")
    // Projection selects whole top-level columns, including every leaf of nested values.
    val selectedNames = schema.fieldNames.toSet
    val physicalSchema = metadata.getFileMetaData.getSchema
    require(selectedNames.subsetOf(physicalSchema.getFields.asScala.map(_.getName).toSet),
      "Selected cache columns are absent from the physical schema")
    val selectedSchema = new MessageType(physicalSchema.getName,
      physicalSchema.getFields.asScala.filter { field =>
        selectedNames.contains(field.getName)
      }.asJava)
    val blocks = GpuParquetUtils.clipBlocksToSchema(selectedSchema, metadata.getBlocks)
    val selectedChunks = blocks.flatMap(_.getColumns.asScala)
    // PCBS owns both writers: parquet-mr and cuDF populate sizes for every leaf chunk,
    // including nested leaves. Relocation and standalone footer writing preserve these sizes.
    val uncompressed = selectedChunks.foldLeft(0L) { (total, column) =>
      Math.addExact(total, column.getTotalUncompressedSize)
    }
    val gpuEstimate = GpuBatchUtils.estimateGpuMemory(schema, rows)
    FileInfo(batch.numRows, batch.buffer.length, math.max(uncompressed, gpuEstimate), metadata,
      footerStart(source), selectedSchema)
  }

  /** Owns its spillable file; every materialized buffer reference belongs to its caller. */
  final class StagedFile(val info: FileInfo, val buffer: SpillableHostBuffer)
      extends AutoCloseable {
    private var closed = false

    def getHostBuffer(): HostMemoryBuffer = synchronized {
      require(!closed, "Staged Parquet file is closed")
      buffer.getDataHostBuffer()
    }

    override def close(): Unit = synchronized {
      if (!closed) {
        closed = true
        buffer.close()
      }
    }
  }

  def stage(batch: ParquetCachedBatch, info: FileInfo): StagedFile = {
    require(batch.numRows == info.rows && batch.buffer.length == info.encodedBytes,
      "Staged record does not match its metadata")
    if (info.selectedSchema == info.parquetSchema) {
      val spillable = withRetryNoSplit[SpillableHostBuffer] {
        closeOnExcept(HostAlloc.alloc(batch.buffer.length)) { buffer =>
          buffer.setBytes(0, batch.buffer, 0, batch.buffer.length)
          SpillableHostBuffer(buffer, batch.buffer.length, SpillPriorities.ACTIVE_BATCHING_PRIORITY)
        }
      }
      new StagedFile(info, spillable)
    } else {
      // Reuse scan clipping and relocation; stage only the chunks cuDF will actually read.
      // Whole top-level fields preserve all nested leaves, validity and dictionary pages.
      var position = Magic.length.toLong
      val ranges = ArrayBuffer.empty[(Long, Int)]
      val blocks = GpuParquetUtils.clipBlocksToSchema(
        info.selectedSchema, info.metadata.getBlocks).map { block =>
        val (rewritten, copies) = layout(block, position, info.footerStart)
        copies.foreach { case (_, bytes) => position = Math.addExact(position, bytes.toLong) }
        ranges ++= copies
        rewritten
      }
      val original = info.metadata.getFileMetaData
      val metadata = new ParquetMetadata(new FileMetaData(info.selectedSchema,
        original.getKeyValueMetaData, original.getCreatedBy), blocks.asJava)
      val tail = footerWithTrailer(metadata, blocks)
      val length = Math.toIntExact(Math.addExact(position, tail.length.toLong))
      val spillable = withRetryNoSplit[SpillableHostBuffer] {
        closeOnExcept(HostAlloc.alloc(length)) { buffer =>
          buffer.setBytes(0, Magic, 0, Magic.length)
          var output = Magic.length.toLong
          ranges.foreach { case (offset, bytes) =>
            buffer.setBytes(output, batch.buffer, offset, bytes)
            output += bytes
          }
          buffer.setBytes(output, tail, 0, tail.length)
          SpillableHostBuffer(buffer, length, SpillPriorities.ACTIVE_BATCHING_PRIORITY)
        }
      }
      new StagedFile(info.copy(encodedBytes = length, metadata = metadata,
        footerStart = position), spillable)
    }
  }

  def stage(batch: ParquetCachedBatch, schema: StructType): StagedFile =
    stage(batch, describe(batch, schema))

  /**
   * One logical Parquet file. Owns acquired references, column slices and framing buffers;
   * the caller still owns the staged files. Keep this open through native reader consumption.
   */
  final class LogicalFile private[ParquetCachedBatchFiles] (
      val buffers: Array[HostMemoryBuffer],
      val numRows: Long,
      resources: Seq[HostMemoryBuffer]) extends AutoCloseable {
    private var closed = false

    override def close(): Unit = synchronized {
      if (!closed) {
        closed = true
        resources.safeClose()
      }
    }
  }

  /**
   * Assemble column-chunk views and a rewritten footer without copying the encoded payload.
   * Input files may have multiple row groups. All files must have the same physical schema.
   */
  def logicalFile(files: Seq[StagedFile]): LogicalFile =
    logicalFile(files, _.getHostBuffer())

  private[parquet] def logicalFile(files: Seq[StagedFile],
      materialize: StagedFile => HostMemoryBuffer): LogicalFile = {
    require(files.nonEmpty, "At least one Parquet file is required")
    val schema = files.head.info.parquetSchema
    require(files.forall(_.info.parquetSchema == schema), "Parquet file schemas differ")
    val rows = files.foldLeft(0L)((count, file) => Math.addExact(count, file.info.rows.toLong))
    require(rows <= Int.MaxValue, "Combined cached rows exceed the columnar batch row limit")
    val blocks = ArrayBuffer.empty[BlockMetaData]
    var position = Magic.length.toLong
    val plans = files.map { file =>
      val ranges = file.info.metadata.getBlocks.asScala.flatMap { original =>
        val (rewritten, columnRanges) = layout(original, position, file.info.footerStart)
        columnRanges.foreach { case (_, bytes) =>
          position = Math.addExact(position, bytes.toLong)
        }
        blocks += rewritten
        columnRanges
      }.toVector
      (file, ranges)
    }
    val footerAndTrailer = footerWithTrailer(files.head.info.metadata, blocks.toSeq)
    // A retry must release all earlier parents and slices before waiting for memory.
    withRetryNoSplit[LogicalFile] {
      closeOnExcept(ArrayBuffer.empty[HostMemoryBuffer]) { resources =>
        // Allocate framing before holding any unspillable input references.
        val header = HostAlloc.alloc(Magic.length)
        resources += header
        header.setBytes(0, Magic, 0, Magic.length)
        val tail = HostAlloc.alloc(footerAndTrailer.length)
        resources += tail
        tail.setBytes(0, footerAndTrailer, 0, footerAndTrailer.length)
        val buffers = ArrayBuffer(header)
        plans.foreach { case (file, ranges) =>
          val parent = materialize(file)
          resources += parent
          ranges.foreach { case (offset, bytes) =>
            val slice = parent.slice(offset, bytes)
            resources += slice
            buffers += slice
          }
        }
        buffers += tail
        new LogicalFile(buffers.toArray, rows, resources.toVector)
      }
    }
  }
}
