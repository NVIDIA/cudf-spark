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

import java.io.{ByteArrayInputStream, EOFException, IOException}
import java.util.Arrays

import scala.collection.JavaConverters._
import scala.collection.mutable

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import com.nvidia.spark.rapids.parquet.ParquetFooterUtils
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.bytes.BytesInput
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPage
import org.apache.iceberg.shaded.org.apache.parquet.column.values.bloomfilter.{BlockSplitBloomFilter, BloomFilter}
import org.apache.iceberg.shaded.org.apache.parquet.format.{BloomFilterHeader, PageHeader, Util}
import org.apache.iceberg.shaded.org.apache.parquet.format.converter.ParquetMetadataConverter
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.{BlockMetaData, ColumnChunkMetaData, ColumnPath}

private[hadoop] object GpuParquetMetadataReader {
  case class Range(offset: Long, length: Int)

  /** Bloom sections are often adjacent across row groups. Retain one bounded response. */
  class BloomReadAhead(fileLength: () => Long) {
    private val ReadAheadBytes = 32 * 1024
    private var start = 0L
    private var bytes = Array.emptyByteArray

    def read(ranges: Seq[Range])(fallback: Seq[Range] => Seq[Array[Byte]]): Seq[Array[Byte]] = {
      if (ranges.isEmpty) {
        Seq.empty
      } else {
        val first = ranges.map(_.offset).min
        val last = ranges.map(r => r.offset + r.length).max
        val size = fileLength()
        if (ranges.exists(r => r.offset < 0 || r.length <= 0 || r.offset > size - r.length)) {
          throw new IOException("Invalid Parquet bloom range")
        }
        if (last - first > ReadAheadBytes) {
          fallback(ranges)
        } else {
          if (first < start || last > start + bytes.length) {
            val fetched = fallback(Seq(Range(first, math.min(ReadAheadBytes, size - first).toInt)))
            start = first
            bytes = fetched.head
          }
          ranges.map { range =>
            val offset = (range.offset - start).toInt
            Arrays.copyOfRange(bytes, offset, offset + range.length)
          }
        }
      }
    }

    def clear(): Unit = { bytes = Array.emptyByteArray }
  }
}

/** Bounded, batched metadata reads and prefetched bytes for one row group. */
private[hadoop] class GpuParquetMetadataReader(
    input: RapidsInputFile,
    fileLength: () => Long,
    options: ParquetReadOptions,
    block: BlockMetaData,
    predicateColumns: () => Set[ColumnPath],
    bloomReadAhead: GpuParquetMetadataReader.BloomReadAhead) {
  import GpuParquetMetadataReader.Range

  private val HeaderReadSize = 4096
  private val MaxBatchBytes = 8 * 1024 * 1024
  private val MaxBatchRanges = 32
  private val converter = new ParquetMetadataConverter(options)

  private case class Request(column: ColumnChunkMetaData, offset: Long, limit: Long, initial: Int)
  private case class Header[T](value: T, size: Int, bodySize: Int)
  private case class Record[T](header: T, body: Array[Byte])

  private class HeaderInput(bytes: Array[Byte]) extends ByteArrayInputStream(bytes) {
    var exhausted = false
    def position: Int = pos
    override def read(): Int = {
      val result = super.read()
      if (result < 0) exhausted = true
      result
    }
    override def read(out: Array[Byte], offset: Int, length: Int): Int = {
      val result = super.read(out, offset, length)
      if (result < 0 && length > 0) exhausted = true
      result
    }
  }

  private def end(offset: Long, length: Long): Long = {
    val size = fileLength()
    if (offset < 0 || length <= 0 || length > size || offset > size - length) {
      throw new IOException(s"Invalid Parquet metadata range: $offset + $length in $size bytes")
    }
    offset + length
  }

  private def request(column: ColumnChunkMetaData, offset: Long, limit: Long,
      knownLength: Long): Request = {
    end(offset, limit - offset)
    val initial = if (knownLength > 0 && knownLength <= MaxBatchBytes) knownLength
      else math.min(HeaderReadSize.toLong, limit - offset)
    Request(column, offset, limit, initial.toInt)
  }

  private def dictionaryRequest(column: ColumnChunkMetaData): Request = {
    // Match Parquet's starting-position workaround for old writers' dictionary offsets.
    val start = column.getStartingPos
    val limit = end(start, column.getTotalSize)
    val span = column.getFirstDataPageOffset - start
    request(column, start, limit, if (span > 0 && span <= limit - start) span else 0)
  }

  private def bloomRequest(column: ColumnChunkMetaData): Request = {
    val start = column.getBloomFilterOffset
    val length = column.getBloomFilterLength
    val limit = if (length > 0) end(start, length) else fileLength()
    request(column, start, limit, length)
  }

  private def dictionaryHeader(in: HeaderInput): Option[Header[PageHeader]] = {
    val page = Util.readPageHeader(in)
    if (!page.isSetDictionary_page_header) {
      None
    } else {
      if (page.getCompressed_page_size < 0 || page.getUncompressed_page_size < 0 ||
          page.getDictionary_page_header.getNum_values < 0) {
        throw new IOException("Negative Parquet dictionary size")
      }
      Some(Header(page, in.position, page.getCompressed_page_size))
    }
  }

  private def bloomHeader(in: HeaderInput): Option[Header[BloomFilterHeader]] = {
    val header = Util.readBloomFilterHeader(in)
    val size = header.getNumBytes
    if (size <= 0 || size > BlockSplitBloomFilter.UPPER_BOUND_BYTES || size % 32 != 0 ||
        !header.getHash.isSetXXHASH || !header.getAlgorithm.isSetBLOCK ||
        !header.getCompression.isSetUNCOMPRESSED) {
      None
    } else {
      Some(Header(header, in.position, size))
    }
  }

  /** Failed speculative reads must not fail a predicate which never needs that column. */
  private class Prefetch[T](
      eligible: ColumnChunkMetaData => Boolean,
      plan: ColumnChunkMetaData => Request,
      parse: HeaderInput => Option[Header[T]],
      read: Seq[Range] => Seq[Array[Byte]]) {
    private val records = mutable.Map.empty[ColumnPath, Option[Record[T]]]
    private var attempted = false

    def take(column: ColumnChunkMetaData): Option[Record[T]] = {
      if (!records.contains(column.getPath)) {
        val candidates = if (attempted) {
          Seq(column)
        } else {
          attempted = true
          val others = block.getColumns.asScala.filter { other =>
            other.getPath != column.getPath && eligible(other) &&
              predicateColumns().contains(other.getPath)
          }
          (column +: others.toSeq).take(MaxBatchRanges)
        }
        val loaded = try {
          load(candidates, plan, parse, read)
        } catch {
          case _: IOException if candidates.size > 1 => load(Seq(column), plan, parse, read)
        }
        records ++= loaded
      }
      records.remove(column.getPath).get
    }

    def clear(): Unit = records.clear()
  }

  private val dictionaries = new Prefetch[PageHeader](_.hasDictionaryPage,
    dictionaryRequest, dictionaryHeader, readRanges)
  private val blooms = new Prefetch[BloomFilterHeader](_.getBloomFilterOffset >= 0,
    bloomRequest, bloomHeader, ranges => bloomReadAhead.read(ranges)(readRanges))

  def readDictionary(column: ColumnChunkMetaData): DictionaryPage = {
    if (!column.hasDictionaryPage) {
      null
    } else {
      dictionaries.take(column).map { record =>
        val header = record.header
        val dictionary = header.getDictionary_page_header
        val decompressor = options.getCodecFactory.getDecompressor(column.getCodec)
        // The heap copy survives the HMB read and remains valid until the native store copies it.
        new DictionaryPage(decompressor.decompress(BytesInput.from(record.body),
          header.getUncompressed_page_size), dictionary.getNum_values,
          converter.getEncoding(dictionary.getEncoding))
      }.orNull
    }
  }

  def readBloomFilter(column: ColumnChunkMetaData): BloomFilter = {
    if (column.getBloomFilterOffset < 0) null
    else blooms.take(column).map(record => new BlockSplitBloomFilter(record.body)).orNull
  }

  def clear(): Unit = {
    dictionaries.clear()
    blooms.clear()
  }

  private def load[T](columns: Seq[ColumnChunkMetaData], plan: ColumnChunkMetaData => Request,
      parse: HeaderInput => Option[Header[T]],
      read: Seq[Range] => Seq[Array[Byte]]): Map[ColumnPath, Option[Record[T]]] = {
    // Bound speculative memory. A requested record larger than the budget is read individually.
    var budget = MaxBatchBytes.toLong
    val requests = columns.flatMap { column =>
      val r = plan(column)
      if (column == columns.head || r.initial <= budget) {
        budget -= r.initial
        Some(r)
      } else None
    }
    val bytes = mutable.Map(requests.zip(read(requests.map(r =>
      Range(r.offset, r.initial)))): _*)
    val headers = mutable.Map.empty[Request, Option[Header[T]]]
    var pending = requests
    while (pending.nonEmpty) {
      val extensions = mutable.ArrayBuffer.empty[(Request, Range)]
      var remaining = MaxBatchBytes.toLong - bytes.valuesIterator.map(_.length.toLong).sum
      pending.foreach { r =>
        val in = new HeaderInput(bytes(r))
        try {
          headers(r) = parse(in)
        } catch {
          case _: IOException if in.exhausted =>
            val length = bytes(r).length
            val next = math.min(math.min(r.limit - r.offset, Int.MaxValue.toLong),
              length.toLong * 2).toInt
            if (next <= length) throw new EOFException(s"Truncated Parquet header: ${r.offset}")
            if (r == requests.head || next - length <= remaining) {
              extensions += r -> Range(r.offset + length, next - length)
              remaining -= next - length
            } else {
              bytes.remove(r) // Retry this speculative column only if it is actually requested.
            }
        }
      }
      read(extensions.map(_._2).toSeq).zip(extensions).foreach {
        case (extra, (r, _)) => bytes(r) = bytes(r) ++ extra
      }
      pending = extensions.map(_._1).toSeq
    }

    budget = MaxBatchBytes
    val retained = requests.filter { r =>
      headers.get(r).exists { header =>
        val length = header.map(h => h.size.toLong + h.bodySize).getOrElse(0L)
        if (length > Int.MaxValue || length > r.limit - r.offset) {
          throw new IOException(s"Parquet metadata exceeds its range at ${r.offset}")
        }
        if (r == requests.head || length <= budget) {
          budget -= length
          true
        } else {
          bytes.remove(r)
          false
        }
      }
    }
    val missing = retained.flatMap { r =>
      headers(r).flatMap { header =>
        val length = header.size + header.bodySize
        if (length > bytes(r).length) {
          Some(r -> Range(r.offset + bytes(r).length, length - bytes(r).length))
        } else None
      }
    }
    read(missing.map(_._2)).zip(missing).foreach {
      case (extra, (r, _)) => bytes(r) = bytes(r) ++ extra
    }
    retained.map { r =>
      r.column.getPath -> headers(r).map { header =>
        Record(header.value,
          Arrays.copyOfRange(bytes(r), header.size, header.size + header.bodySize))
      }
    }.toMap
  }

  private def readRanges(ranges: Seq[Range]): Seq[Array[Byte]] = {
    val result = mutable.ArrayBuffer.empty[Array[Byte]]
    var remaining = ranges
    while (remaining.nonEmpty) {
      var size = 0L
      val batch = remaining.take(MaxBatchRanges).takeWhile { range =>
        val include = size == 0 || size + range.length <= MaxBatchBytes
        if (include) size += range.length
        include
      }
      withResource(HostMemoryBuffer.allocate(size)) { output =>
        var destination = 0L
        val copies = batch.map { range =>
          end(range.offset, range.length)
          val copy = new CopyRange(range.offset, range.length, destination)
          destination += range.length
          copy
        }
        input.readVectored(output, copies.asJava)
        copies.foreach { copy =>
          result += ParquetFooterUtils.readBytesFromBuffer(
            output, copy.getOutputOffset, copy.getLength.toInt)
        }
      }
      remaining = remaining.drop(batch.size)
    }
    result.toSeq
  }
}
