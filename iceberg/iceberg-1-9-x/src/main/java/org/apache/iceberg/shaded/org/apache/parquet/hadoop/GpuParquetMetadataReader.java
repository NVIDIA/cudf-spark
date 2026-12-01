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

import static org.apache.iceberg.shaded.org.apache.parquet.hadoop.GpuParquetFileReader.MAX_BATCH_BYTES;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.util.Set;
import java.util.function.Supplier;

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

/** Owns one row group's native decoded caches and prefetched metadata. */
final class GpuParquetMetadataReader implements AutoCloseable {
  private static final int HEADER_READ_SIZE = 4096;

  private final GpuParquetFileReader reader;
  private final ParquetReadOptions options;
  private final BlockMetaData block;
  private final ParquetMetadataConverter converter;
  private final GpuParquetMetadataPrefetch<PageHeader> dictionaryPrefetch;
  private final GpuParquetMetadataPrefetch<BloomFilterHeader> bloomPrefetch;
  private DictionaryPageReader dictionaries;
  private BloomFilterReader blooms;

  GpuParquetMetadataReader(
      GpuParquetFileReader reader,
      ParquetReadOptions options,
      BlockMetaData block,
      Supplier<Set<ColumnPath>> predicateColumns) {
    this.reader = reader;
    this.options = options;
    this.block = block;
    converter = new ParquetMetadataConverter(options);
    dictionaryPrefetch = new GpuParquetMetadataPrefetch<>(block, predicateColumns,
        ColumnChunkMetaData::hasDictionaryPage, this::dictionaryRequest, this::dictionaryHeader,
        reader::readRanges);
    bloomPrefetch = new GpuParquetMetadataPrefetch<>(block, predicateColumns,
        column -> column.getBloomFilterOffset() >= 0, this::bloomRequest, this::bloomHeader,
        reader::readBloomRanges);
  }

  DictionaryPageReader dictionaryReader() {
    if (dictionaries == null) {
      dictionaries = new DictionaryPageReader(reader, block, options.getAllocator());
    }
    return dictionaries;
  }

  BloomFilterReader bloomReader() {
    if (blooms == null) {
      blooms = new BloomFilterReader(reader, block);
    }
    return blooms;
  }

  private GpuParquetMetadataRequest request(
      ColumnChunkMetaData column, long offset, long limit, long knownLength) throws IOException {
    reader.rangeEnd(offset, limit - offset);
    long initial = knownLength > 0 && knownLength <= MAX_BATCH_BYTES ? knownLength :
        Math.min(HEADER_READ_SIZE, limit - offset);
    return new GpuParquetMetadataRequest(column, offset, limit, (int) initial);
  }

  private GpuParquetMetadataRequest dictionaryRequest(ColumnChunkMetaData column)
      throws IOException {
    // Match Parquet's starting-position workaround for old writers' dictionary offsets.
    long start = column.getStartingPos();
    long limit = reader.rangeEnd(start, column.getTotalSize());
    long span = column.getFirstDataPageOffset() - start;
    return request(column, start, limit, span > 0 && span <= limit - start ? span : 0);
  }

  private GpuParquetMetadataRequest bloomRequest(ColumnChunkMetaData column) throws IOException {
    long start = column.getBloomFilterOffset();
    int length = column.getBloomFilterLength();
    long limit = length > 0 ? reader.rangeEnd(start, length) : reader.getFileLength();
    return request(column, start, limit, length);
  }

  private GpuParquetMetadataHeader<PageHeader> dictionaryHeader(ByteArrayInputStream in)
      throws IOException {
    int available = in.available();
    PageHeader page = Util.readPageHeader(in);
    if (!page.isSetDictionary_page_header()) {
      return null;
    }
    if (page.getCompressed_page_size() < 0 || page.getUncompressed_page_size() < 0 ||
        page.getDictionary_page_header().getNum_values() < 0) {
      throw new IOException("Negative Parquet dictionary size");
    }
    return new GpuParquetMetadataHeader<>(page,
        available - in.available(), page.getCompressed_page_size());
  }

  private GpuParquetMetadataHeader<BloomFilterHeader> bloomHeader(ByteArrayInputStream in)
      throws IOException {
    int available = in.available();
    BloomFilterHeader header = Util.readBloomFilterHeader(in);
    int size = header.getNumBytes();
    if (size <= 0 || size > BlockSplitBloomFilter.UPPER_BOUND_BYTES || size % 32 != 0 ||
        !header.getHash().isSetXXHASH() || !header.getAlgorithm().isSetBLOCK() ||
        !header.getCompression().isSetUNCOMPRESSED()) {
      return null;
    }
    return new GpuParquetMetadataHeader<>(header, available - in.available(), size);
  }

  DictionaryPage readDictionary(ColumnChunkMetaData column) throws IOException {
    if (!column.hasDictionaryPage()) {
      return null;
    }
    GpuParquetMetadataRecord<PageHeader> record = dictionaryPrefetch.take(column);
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
    GpuParquetMetadataRecord<BloomFilterHeader> record = bloomPrefetch.take(column);
    return record == null ? null : new BlockSplitBloomFilter(record.body);
  }

  @Override
  public void close() {
    try (DictionaryPageReader ignored = dictionaries) {
      dictionaries = null;
      blooms = null;
      dictionaryPrefetch.clear();
      bloomPrefetch.clear();
    }
  }
}
