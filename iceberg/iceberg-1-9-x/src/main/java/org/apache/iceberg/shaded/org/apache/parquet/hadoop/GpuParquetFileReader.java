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
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile;
import com.nvidia.spark.rapids.iceberg.parquet.converter.ToIcebergShaded;
import com.nvidia.spark.rapids.parquet.HMBInputFile;
import com.nvidia.spark.rapids.parquet.ParquetFooterUtils;
import org.apache.hadoop.fs.Path;
import org.apache.iceberg.Schema;
import org.apache.iceberg.expressions.Binder;
import org.apache.iceberg.expressions.Expression;
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions;
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPage;
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPageReadStore;
import org.apache.iceberg.shaded.org.apache.parquet.column.page.PageReadStore;
import org.apache.iceberg.shaded.org.apache.parquet.column.values.bloomfilter.BloomFilter;
import org.apache.iceberg.shaded.org.apache.parquet.filter2.compat.FilterCompat;
import org.apache.iceberg.shaded.org.apache.parquet.filter2.compat.RowGroupFilter;
import org.apache.iceberg.shaded.org.apache.parquet.filter2.compat.RowGroupFilter.FilterLevel;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnPath;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.FileMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.FileMetaData.EncryptionType;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ParquetMetadata;
import org.apache.iceberg.shaded.org.apache.parquet.internal.column.columnindex.ColumnIndex;
import org.apache.iceberg.shaded.org.apache.parquet.internal.column.columnindex.OffsetIndex;
import org.apache.iceberg.shaded.org.apache.parquet.internal.filter2.columnindex.ColumnIndexStore;
import org.apache.iceberg.shaded.org.apache.parquet.internal.filter2.columnindex.RowRanges;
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
  private static final Field FOOTER_FIELD = footerField();

  private final IcebergInputFile inputFile;
  private final Path filePath;
  private final ParquetReadOptions options;
  private final scala.collection.immutable.Map<String, GpuMetric> metrics;
  private final GpuParquetBloomReadAhead bloomReadAhead;
  private final Map<Long, GpuParquetRowGroupMetadata> groups = new HashMap<>();
  private final Map<GpuParquetColumnKey, BlockMetaData> blocksByColumn = new HashMap<>();
  private List<BlockMetaData> selectedBlocks;
  private Set<ColumnPath> predicateColumns = Collections.emptySet();
  private boolean closed;
  private boolean fileLengthLoaded;
  private long fileLength;

  private GpuParquetFileReader(
      IcebergInputFile inputFile,
      Path filePath,
      ParquetReadOptions options,
      scala.collection.immutable.Map<String, GpuMetric> metrics,
      InputFile footerFile,
      SeekableInputStream footerStream) throws IOException {
    super(footerFile, footerOptions(options), footerStream);
    this.inputFile = inputFile;
    this.filePath = filePath;
    this.options = options;
    this.metrics = metrics;
    ParquetMetadata footer = getFooter();
    selectedBlocks = footer.getBlocks();
    bloomReadAhead = new GpuParquetBloomReadAhead(this::getFileLength);
    for (BlockMetaData block : footer.getBlocks()) {
      for (ColumnChunkMetaData column : block.getColumns()) {
        blocksByColumn.put(new GpuParquetColumnKey(column), block);
      }
    }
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

  private long getFileLength() throws IOException {
    if (!fileLengthLoaded) {
      fileLength = inputFile.getLength();
      fileLengthLoaded = true;
    }
    return fileLength;
  }

  void checkOpen() {
    if (closed) {
      throw new IllegalArgumentException("Parquet metadata reader is closed");
    }
  }

  private GpuParquetRowGroupMetadata group(BlockMetaData block) {
    checkOpen();
    return groups.computeIfAbsent(block.getStartingPos(), ignored -> {
      GpuParquetMetadataReader reads = new GpuParquetMetadataReader(inputFile,
          this::getFileLength, options, block, () -> predicateColumns, bloomReadAhead);
      return new GpuParquetRowGroupMetadata(this, block, options.getAllocator(), reads);
    });
  }

  private GpuParquetRowGroupMetadata group(ColumnChunkMetaData column) {
    BlockMetaData block = blocksByColumn.get(new GpuParquetColumnKey(column));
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
    try (GpuParquetRowGroupMetadata ignored = groups.remove(block.getStartingPos())) {
      // Closing the removed context invalidates its stores and releases its buffers.
    }
  }

  /** Uses the parent's parsed-footer cache and fills it through FileCache/readTail on a miss. */
  @Override
  public ParquetMetadata getFooter() {
    try {
      ParquetMetadata footer = (ParquetMetadata) FOOTER_FIELD.get(this);
      if (footer == null) {
        checkOpen();
        try (HostMemoryBuffer buffer = ParquetFooterUtils.getFooterBuffer(inputFile, metrics,
            () -> ParquetFooterUtils.readFooterBufferFromInputFile(inputFile, filePath))) {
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

  @Override
  public FileMetaData getFileMetaData() {
    return getFooter().getFileMetaData();
  }

  @Override
  public List<BlockMetaData> getRowGroups() {
    return selectedBlocks;
  }

  @Override
  public long getRecordCount() {
    return selectedBlocks.stream().mapToLong(BlockMetaData::getRowCount).sum();
  }

  @Override
  public String getFile() {
    return inputFile.path();
  }

  @Deprecated
  @Override
  public Path getPath() {
    return filePath;
  }

  @Override
  public DictionaryPageReader getDictionaryReader(BlockMetaData block) {
    return group(block).dictionaryReader();
  }

  @Override
  public DictionaryPageReader getDictionaryReader(int index) {
    return index < 0 || index >= selectedBlocks.size() ? null :
        getDictionaryReader(selectedBlocks.get(index));
  }

  @Override
  public DictionaryPage readDictionary(ColumnChunkMetaData column) throws IOException {
    return group(column).readDictionary(column);
  }

  @Override
  public BloomFilterReader getBloomFilterDataReader(BlockMetaData block) {
    return group(block).bloomReader();
  }

  @Override
  public BloomFilterReader getBloomFilterDataReader(int index) {
    return index < 0 || index >= selectedBlocks.size() ? null :
        getBloomFilterDataReader(selectedBlocks.get(index));
  }

  @Override
  public BloomFilter readBloomFilter(ColumnChunkMetaData column) throws IOException {
    return group(column).readBloomFilter(column);
  }

  private void filterBlocks() throws IOException {
    ParquetMetadata footer = getFooter();
    if (footer.getFileMetaData().getEncryptionType() != EncryptionType.UNENCRYPTED) {
      throw new UnsupportedOperationException("GPU Iceberg does not support encrypted Parquet");
    }
    if (FilterCompat.isFilteringRequired(options.getRecordFilter())) {
      List<FilterLevel> levels = new ArrayList<>();
      if (options.useStatsFilter()) {
        levels.add(FilterLevel.STATISTICS);
      }
      if (options.useDictionaryFilter()) {
        levels.add(FilterLevel.DICTIONARY);
      }
      if (options.useBloomFilter()) {
        levels.add(FilterLevel.BLOOMFILTER);
      }
      List<BlockMetaData> selected = new ArrayList<>();
      for (BlockMetaData block : footer.getBlocks()) {
        try {
          selected.addAll(RowGroupFilter.filterRowGroups(levels, options.getRecordFilter(),
              Collections.singletonList(block), this));
        } finally {
          releaseRowGroup(block);
        }
      }
      selectedBlocks = selected;
    }
  }

  // The superclass stream contains only footer bytes, so data/index APIs must not use it.
  private UnsupportedOperationException unsupported() {
    return new UnsupportedOperationException("GPU ParquetFileReader reads pruning metadata only");
  }

  @Override
  public PageReadStore readRowGroup(int index) {
    throw unsupported();
  }

  @Override
  public PageReadStore readNextRowGroup() {
    throw unsupported();
  }

  @Override
  public PageReadStore readFilteredRowGroup(int index) {
    throw unsupported();
  }

  @Override
  public ColumnChunkPageReadStore readFilteredRowGroup(int index, RowRanges ranges) {
    throw unsupported();
  }

  @Override
  public PageReadStore readNextFilteredRowGroup() {
    throw unsupported();
  }

  @Override
  public ColumnIndex readColumnIndex(ColumnChunkMetaData column) {
    throw unsupported();
  }

  @Override
  public OffsetIndex readOffsetIndex(ColumnChunkMetaData column) {
    throw unsupported();
  }

  @Override
  public ColumnIndexStore getColumnIndexStore(int index) {
    throw unsupported();
  }

  @Override
  public void appendTo(ParquetFileWriter writer) {
    throw unsupported();
  }

  @Override
  public boolean skipNextRowGroup() {
    throw unsupported();
  }

  @Override
  public DictionaryPageReadStore getNextDictionaryReader() {
    throw unsupported();
  }

  @Override
  public long getFilteredRecordCount() {
    if (options.useColumnIndexFilter() &&
        FilterCompat.isFilteringRequired(options.getRecordFilter())) {
      throw unsupported();
    }
    return getRecordCount();
  }

  @Override
  public void close() throws IOException {
    if (!closed) {
      closed = true;
      try {
        List<GpuParquetRowGroupMetadata> remaining = new ArrayList<>(groups.values());
        groups.clear();
        bloomReadAhead.clear();
        AutoCloseables.uncheckedClose(remaining);
      } finally {
        super.close(); // Owns the shared codec factory and the in-memory stream.
      }
    }
  }

  // A constructor must not invoke the subclass's pruning methods before its fields exist.
  private static ParquetReadOptions footerOptions(ParquetReadOptions options) {
    return ParquetReadOptions.builder().copy(options).withRecordFilter(FilterCompat.NOOP).build();
  }

  public static ParquetFileReader openReader(
      IcebergInputFile inputFile,
      Path filePath,
      ParquetReadOptions options,
      scala.collection.immutable.Map<String, GpuMetric> metrics) throws IOException {
    GpuParquetFileReader reader = null;
    try {
      // The footer buffer is needed only while the parent parses its in-memory contents.
      // The shared cache keeps its own entry; this reader needs only the parsed metadata.
      try (HostMemoryBuffer buffer = ParquetFooterUtils.getFooterBuffer(inputFile, metrics,
          () -> ParquetFooterUtils.readFooterBufferFromInputFile(inputFile, filePath))) {
        InputFile file = ToIcebergShaded.shade(new HMBInputFile(buffer));
        SeekableInputStream stream = file.newStream();
        try {
          reader = new GpuParquetFileReader(inputFile, filePath, options, metrics, file, stream);
        } catch (Throwable failure) {
          try (SeekableInputStream failedStream = stream) {
            throw failure;
          }
        }
      }
      reader.filterBlocks();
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
