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

package org.apache.iceberg.shaded.org.apache.parquet.hadoop;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.function.Supplier;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange;
import com.nvidia.spark.rapids.parquet.ParquetFooterUtils;
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions;
import org.apache.iceberg.shaded.org.apache.parquet.bytes.BytesInput;
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPage;
import org.apache.iceberg.shaded.org.apache.parquet.column.values.bloomfilter.BlockSplitBloomFilter;
import org.apache.iceberg.shaded.org.apache.parquet.column.values.bloomfilter.BloomFilter;
import org.apache.iceberg.shaded.org.apache.parquet.format.BloomFilterHeader;
import org.apache.iceberg.shaded.org.apache.parquet.format.DictionaryPageHeader;
import org.apache.iceberg.shaded.org.apache.parquet.format.PageHeader;
import org.apache.iceberg.shaded.org.apache.parquet.format.Util;
import org.apache.iceberg.shaded.org.apache.parquet.format.converter.ParquetMetadataConverter;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnPath;

/** Bounded, batched metadata reads and prefetched bytes for one row group. */
final class GpuParquetMetadataReader {
  private static final int HEADER_READ_SIZE = 4096;
  static final int MAX_BATCH_BYTES = 8 * 1024 * 1024;
  static final int MAX_BATCH_RANGES = 32;

  private final RapidsInputFile input;
  private final GpuParquetFileLength fileLength;
  private final ParquetReadOptions options;
  private final ParquetMetadataConverter converter;
  private final GpuParquetMetadataPrefetch<PageHeader> dictionaries;
  private final GpuParquetMetadataPrefetch<BloomFilterHeader> blooms;

  GpuParquetMetadataReader(
      RapidsInputFile input,
      GpuParquetFileLength fileLength,
      ParquetReadOptions options,
      BlockMetaData block,
      Supplier<Set<ColumnPath>> predicateColumns,
      GpuParquetBloomReadAhead bloomReadAhead) {
    this.input = input;
    this.fileLength = fileLength;
    this.options = options;
    converter = new ParquetMetadataConverter(options);
    dictionaries = new GpuParquetMetadataPrefetch<>(block, predicateColumns,
        ColumnChunkMetaData::hasDictionaryPage, this::dictionaryRequest, this::dictionaryHeader,
        this::readRanges);
    blooms = new GpuParquetMetadataPrefetch<>(block, predicateColumns,
        column -> column.getBloomFilterOffset() >= 0, this::bloomRequest, this::bloomHeader,
        ranges -> bloomReadAhead.read(ranges, this::readRanges));
  }

  private long end(long offset, long length) throws IOException {
    long size = fileLength.get();
    if (offset < 0 || length <= 0 || length > size || offset > size - length) {
      throw new IOException("Invalid Parquet metadata range: " + offset + " + " + length +
          " in " + size + " bytes");
    }
    return offset + length;
  }

  private GpuParquetMetadataRequest request(
      ColumnChunkMetaData column, long offset, long limit, long knownLength) throws IOException {
    end(offset, limit - offset);
    long initial = knownLength > 0 && knownLength <= MAX_BATCH_BYTES ? knownLength :
        Math.min(HEADER_READ_SIZE, limit - offset);
    return new GpuParquetMetadataRequest(column, offset, limit, (int) initial);
  }

  private GpuParquetMetadataRequest dictionaryRequest(ColumnChunkMetaData column)
      throws IOException {
    // Match Parquet's starting-position workaround for old writers' dictionary offsets.
    long start = column.getStartingPos();
    long limit = end(start, column.getTotalSize());
    long span = column.getFirstDataPageOffset() - start;
    return request(column, start, limit, span > 0 && span <= limit - start ? span : 0);
  }

  private GpuParquetMetadataRequest bloomRequest(ColumnChunkMetaData column) throws IOException {
    long start = column.getBloomFilterOffset();
    int length = column.getBloomFilterLength();
    long limit = length > 0 ? end(start, length) : fileLength.get();
    return request(column, start, limit, length);
  }

  private GpuParquetMetadataHeader<PageHeader> dictionaryHeader(GpuParquetHeaderInput in)
      throws IOException {
    PageHeader page = Util.readPageHeader(in);
    if (!page.isSetDictionary_page_header()) {
      return null;
    }
    if (page.getCompressed_page_size() < 0 || page.getUncompressed_page_size() < 0 ||
        page.getDictionary_page_header().getNum_values() < 0) {
      throw new IOException("Negative Parquet dictionary size");
    }
    return new GpuParquetMetadataHeader<>(page, in.position(), page.getCompressed_page_size());
  }

  private GpuParquetMetadataHeader<BloomFilterHeader> bloomHeader(GpuParquetHeaderInput in)
      throws IOException {
    BloomFilterHeader header = Util.readBloomFilterHeader(in);
    int size = header.getNumBytes();
    if (size <= 0 || size > BlockSplitBloomFilter.UPPER_BOUND_BYTES || size % 32 != 0 ||
        !header.getHash().isSetXXHASH() || !header.getAlgorithm().isSetBLOCK() ||
        !header.getCompression().isSetUNCOMPRESSED()) {
      return null;
    }
    return new GpuParquetMetadataHeader<>(header, in.position(), size);
  }

  DictionaryPage readDictionary(ColumnChunkMetaData column) throws IOException {
    if (!column.hasDictionaryPage()) {
      return null;
    }
    GpuParquetMetadataRecord<PageHeader> record = dictionaries.take(column);
    if (record == null) {
      return null;
    }
    PageHeader header = record.header;
    DictionaryPageHeader dictionary = header.getDictionary_page_header();
    // The heap copy survives the HMB read and remains valid until the native store copies it.
    return new DictionaryPage(options.getCodecFactory().getDecompressor(column.getCodec())
        .decompress(BytesInput.from(record.body), header.getUncompressed_page_size()),
        dictionary.getNum_values(), converter.getEncoding(dictionary.getEncoding()));
  }

  BloomFilter readBloomFilter(ColumnChunkMetaData column) throws IOException {
    if (column.getBloomFilterOffset() < 0) {
      return null;
    }
    GpuParquetMetadataRecord<BloomFilterHeader> record = blooms.take(column);
    return record == null ? null : new BlockSplitBloomFilter(record.body);
  }

  void clear() {
    dictionaries.clear();
    blooms.clear();
  }

  private List<byte[]> readRanges(List<GpuParquetMetadataRange> ranges) throws IOException {
    List<byte[]> result = new ArrayList<>(ranges.size());
    int first = 0;
    while (first < ranges.size()) {
      long size = 0;
      int limit = first;
      while (limit < ranges.size() && limit - first < MAX_BATCH_RANGES) {
        GpuParquetMetadataRange range = ranges.get(limit);
        if (size != 0 && size + range.length > MAX_BATCH_BYTES) {
          break;
        }
        size += range.length;
        ++limit;
      }
      try (HostMemoryBuffer output = HostMemoryBuffer.allocate(size)) {
        long destination = 0;
        List<CopyRange> copies = new ArrayList<>(limit - first);
        for (int i = first; i < limit; ++i) {
          GpuParquetMetadataRange range = ranges.get(i);
          end(range.offset, range.length);
          copies.add(new CopyRange(range.offset, range.length, destination));
          destination += range.length;
        }
        input.readVectored(output, copies);
        for (CopyRange copy : copies) {
          result.add(ParquetFooterUtils.readBytesFromBuffer(
              output, copy.getOutputOffset(), (int) copy.getLength()));
        }
      }
      first = limit;
    }
    return result;
  }
}
