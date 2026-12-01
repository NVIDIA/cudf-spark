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

import java.io.Closeable;
import java.io.IOException;
import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile;
import com.nvidia.spark.rapids.iceberg.parquet.converter.ToIcebergShaded;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange;
import com.nvidia.spark.rapids.parquet.HMBInputFile;
import com.nvidia.spark.rapids.parquet.ParquetFooterUtils;
import org.apache.hadoop.fs.Path;
import org.apache.iceberg.Schema;
import org.apache.iceberg.expressions.Binder;
import org.apache.iceberg.expressions.Expression;
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions;
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPage;
import org.apache.iceberg.shaded.org.apache.parquet.column.values.bloomfilter.BloomFilter;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnPath;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.FileMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.FileMetaData.EncryptionType;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ParquetMetadata;
import org.apache.iceberg.shaded.org.apache.parquet.io.InputFile;
import org.apache.iceberg.shaded.org.apache.parquet.io.ParquetDecodingException;
import org.apache.iceberg.shaded.org.apache.parquet.io.SeekableInputStream;
import org.apache.iceberg.shaded.org.apache.parquet.schema.MessageType;
import org.apache.iceberg.shaded.org.apache.parquet.schema.Type;
import org.apache.iceberg.shaded.org.apache.parquet.util.AutoCloseables;

/**
 * Iceberg 1.9 metadata reader. The parent parses an in-memory cached footer; metadata needed
 * for pruning is fetched through RapidsInputFile's bounded range APIs. cuDF reads data pages.
 * This package gives access to Parquet's dictionary hook and its allocator-owned page cache.
 */
public class GpuParquetFileReader extends ParquetFileReader {
  static final int MAX_BATCH_BYTES = 8 * 1024 * 1024;
  static final int MAX_BATCH_RANGES = 32;
  private static final int BLOOM_READ_AHEAD_BYTES = 32 * 1024;
  private static final Field FOOTER_FIELD = footerField();

  private final IcebergInputFile inputFile;
  private final ParquetReadOptions options;
  private final scala.collection.immutable.Map<String, GpuMetric> metrics;
  private final Map<Long, GpuParquetMetadataReader> groups = new HashMap<>();
  // Native dictionary and bloom readers pass back the columns from these same blocks.
  private final Map<ColumnChunkMetaData, BlockMetaData> blocksByColumn = new IdentityHashMap<>();
  private Set<ColumnPath> predicateColumns = Collections.emptySet();
  private long bloomStart;
  private byte[] bloomBytes = new byte[0];
  private boolean closed;
  private boolean fileLengthLoaded;
  private long fileLength;

  private GpuParquetFileReader(
      IcebergInputFile inputFile,
      ParquetReadOptions options,
      scala.collection.immutable.Map<String, GpuMetric> metrics,
      InputFile footerFile,
      SeekableInputStream footerStream) throws IOException {
    // GPU reader options contain split bounds; Iceberg predicates run after construction.
    super(footerFile, options, footerStream);
    this.inputFile = inputFile;
    this.options = options;
    this.metrics = metrics;
  }

  private static Field footerField() {
    try {
      // Parquet exposes no accessor for its cache without also allowing a native stream read.
      Field field = ParquetFileReader.class.getDeclaredField("footer");
      field.setAccessible(true);
      return field;
    } catch (ReflectiveOperationException e) {
      throw new IllegalStateException("Cannot access ParquetFileReader.footer", e);
    }
  }

  long getFileLength() throws IOException {
    if (!fileLengthLoaded) {
      fileLength = inputFile.getLength();
      fileLengthLoaded = true;
    }
    return fileLength;
  }

  long rangeEnd(long offset, long length) throws IOException {
    long size = getFileLength();
    if (offset < 0 || length <= 0 || length > size || offset > size - length) {
      throw new IOException("Invalid Parquet metadata range: " + offset + " + " + length +
          " in " + size + " bytes");
    }
    return offset + length;
  }

  List<byte[]> readRanges(List<GpuParquetMetadataRange> ranges) throws IOException {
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
          rangeEnd(range.offset, range.length);
          copies.add(new CopyRange(range.offset, range.length, destination));
          destination += range.length;
        }
        inputFile.readVectored(output, copies);
        for (CopyRange copy : copies) {
          result.add(ParquetFooterUtils.readBytesFromBuffer(
              output, copy.getOutputOffset(), (int) copy.getLength()));
        }
      }
      first = limit;
    }
    return result;
  }

  /** Adjacent bloom sections across row groups share one bounded response. */
  List<byte[]> readBloomRanges(List<GpuParquetMetadataRange> ranges) throws IOException {
    if (ranges.isEmpty()) {
      return Collections.emptyList();
    }
    long first = Long.MAX_VALUE;
    long last = 0;
    for (GpuParquetMetadataRange range : ranges) {
      first = Math.min(first, range.offset);
      last = Math.max(last, rangeEnd(range.offset, range.length));
    }
    if (last - first > BLOOM_READ_AHEAD_BYTES) {
      return readRanges(ranges);
    }
    if (first < bloomStart || last > bloomStart + bloomBytes.length) {
      List<byte[]> fetched = readRanges(Collections.singletonList(
          new GpuParquetMetadataRange(first,
              (int) Math.min(BLOOM_READ_AHEAD_BYTES, getFileLength() - first))));
      bloomStart = first;
      bloomBytes = fetched.get(0);
    }
    List<byte[]> result = new ArrayList<>(ranges.size());
    for (GpuParquetMetadataRange range : ranges) {
      int offset = (int) (range.offset - bloomStart);
      result.add(Arrays.copyOfRange(bloomBytes, offset, offset + range.length));
    }
    return result;
  }

  private void checkOpen() {
    if (closed) {
      throw new IllegalArgumentException("Parquet metadata reader is closed");
    }
  }

  private GpuParquetMetadataReader group(BlockMetaData block) {
    checkOpen();
    return groups.computeIfAbsent(block.getStartingPos(), ignored ->
        new GpuParquetMetadataReader(this, options, block, () -> predicateColumns));
  }

  private GpuParquetMetadataReader group(ColumnChunkMetaData column) {
    checkOpen();
    // Statistics-only filtering needs no column index. Build it on the first metadata read.
    if (blocksByColumn.isEmpty()) {
      for (BlockMetaData candidate : getRowGroups()) {
        for (ColumnChunkMetaData entry : candidate.getColumns()) {
          blocksByColumn.put(entry, candidate);
        }
      }
    }
    BlockMetaData block = blocksByColumn.get(column);
    if (block == null) {
      throw new IllegalArgumentException("Column " + column.getPath() + " is not in this reader");
    }
    return group(block);
  }

  /** Hints affect batching only; columns omitted from the hint are still read on demand. */
  public void setFilterColumns(
      Schema requiredSchema, MessageType fileSchema, Expression filter, boolean caseSensitive) {
    Set<Integer> ids = Binder.boundReferences(requiredSchema.asStruct(),
        Collections.singletonList(filter), caseSensitive);
    Set<ColumnPath> columns = new HashSet<>();
    for (String[] path : fileSchema.getPaths()) {
      Type.ID id = fileSchema.getType(path).getId();
      if (id != null && ids.contains(id.intValue())) {
        columns.add(ColumnPath.get(path));
      }
    }
    predicateColumns = columns;
  }

  /** The GPU filter consumes one row group's dictionaries/blooms before moving to the next. */
  public void releaseRowGroup(BlockMetaData block) {
    try (GpuParquetMetadataReader ignored = groups.remove(block.getStartingPos())) {
      // Closing the removed context releases its dictionary buffers and prefetched bytes.
    }
  }

  /** Supplies file-global row positions and schema metadata from the parent's footer cache. */
  @Override
  public ParquetMetadata getFooter() {
    try {
      ParquetMetadata footer = (ParquetMetadata) FOOTER_FIELD.get(this);
      if (footer == null) {
        checkOpen();
        try (HostMemoryBuffer buffer = ParquetFooterUtils.getFooterBuffer(inputFile, metrics,
            () -> ParquetFooterUtils.readFooterBufferFromInputFile(
                inputFile, new Path(inputFile.path())))) {
          InputFile file = ToIcebergShaded.shade(new HMBInputFile(buffer));
          try (SeekableInputStream stream = file.newStream()) {
            footer = ParquetFileReader.readFooter(file, options, stream);
          }
        }
        FOOTER_FIELD.set(this, footer);
      }
      return footer;
    } catch (IllegalAccessException e) {
      throw new IllegalStateException("Cannot access ParquetFileReader.footer", e);
    } catch (IOException e) {
      throw new ParquetDecodingException("Unable to read file footer for " + inputFile.path(), e);
    }
  }

  /** Called by GpuIcebergParquetReader.filterParquetBlocks for schema projection. */
  @Override
  public FileMetaData getFileMetaData() {
    return getFooter().getFileMetaData();
  }

  /** Called by ParquetReadUtils.rowGroupFilter before Iceberg dictionary pruning. */
  @Override
  public DictionaryPageReader getDictionaryReader(BlockMetaData block) {
    return group(block).dictionaryReader();
  }

  /** Parquet's DictionaryPageReader calls this hook on a decoded-cache miss. */
  @Override
  DictionaryPage readDictionary(ColumnChunkMetaData column) throws IOException {
    return group(column).readDictionary(column);
  }

  /** Called by ParquetReadUtils.rowGroupFilter before Iceberg bloom pruning. */
  @Override
  public BloomFilterReader getBloomFilterDataReader(BlockMetaData block) {
    return group(block).bloomReader();
  }

  /** Parquet's BloomFilterReader calls this hook on a decoded-cache miss. */
  @Override
  public BloomFilter readBloomFilter(ColumnChunkMetaData column) throws IOException {
    return group(column).readBloomFilter(column);
  }

  /** The GPU reader's withResource scope closes outstanding metadata and native resources. */
  @Override
  public void close() throws IOException {
    if (!closed) {
      closed = true;
      try {
        List<GpuParquetMetadataReader> remaining = new ArrayList<>(groups.values());
        groups.clear();
        bloomBytes = new byte[0];
        AutoCloseables.uncheckedClose(remaining);
      } finally {
        super.close(); // Owns the shared codec factory and the in-memory stream.
      }
    }
  }

  public static ParquetFileReader openReader(
      IcebergInputFile inputFile,
      ParquetReadOptions options,
      scala.collection.immutable.Map<String, GpuMetric> metrics) throws IOException {
    GpuParquetFileReader reader = null;
    try {
      // The footer buffer is needed only while the parent parses its in-memory contents.
      // The shared cache keeps its own entry; this reader needs only the parsed metadata.
      try (HostMemoryBuffer buffer = ParquetFooterUtils.getFooterBuffer(inputFile, metrics,
          () -> ParquetFooterUtils.readFooterBufferFromInputFile(
              inputFile, new Path(inputFile.path())))) {
        InputFile file = ToIcebergShaded.shade(new HMBInputFile(buffer));
        SeekableInputStream stream = file.newStream();
        try {
          reader = new GpuParquetFileReader(inputFile, options, metrics, file, stream);
        } catch (Throwable failure) {
          try (SeekableInputStream failedStream = stream) {
            throw failure;
          }
        }
      }
      if (reader.getFileMetaData().getEncryptionType() != EncryptionType.UNENCRYPTED) {
        throw new UnsupportedOperationException("GPU Iceberg does not support encrypted Parquet");
      }
      return reader;
    } catch (Throwable failure) {
      if (reader == null) {
        try (Closeable codecs = () -> options.getCodecFactory().release()) {
          throw failure;
        }
      }
      try (GpuParquetFileReader failedReader = reader) {
        throw failure;
      }
    }
  }
}
