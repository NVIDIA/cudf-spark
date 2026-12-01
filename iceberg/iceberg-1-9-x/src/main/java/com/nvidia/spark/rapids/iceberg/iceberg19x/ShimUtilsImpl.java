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

package com.nvidia.spark.rapids.iceberg.iceberg19x;

import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.RapidsConf;
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile;
import com.nvidia.spark.rapids.iceberg.Iceberg19PlusShimUtils;
import com.nvidia.spark.rapids.iceberg.IcebergDeletionVector;
import com.nvidia.spark.rapids.iceberg.parquet.ParquetReadUtils;
import com.nvidia.spark.rapids.iceberg.parquet.converter.ParquetUnshader;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import org.apache.iceberg.*;
import org.apache.iceberg.expressions.Expression;
import org.apache.iceberg.io.*;
import org.apache.iceberg.io.StorageCredential;
import org.apache.iceberg.io.SupportsStorageCredentials;
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions;
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPageReadStore;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.GpuParquetDictionaryPageReadStore;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileReader;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.schema.MessageType;
import org.apache.iceberg.spark.SparkUtil;
import org.apache.iceberg.spark.source.GpuSparkCopyOnWriteV1Scan;
import org.apache.iceberg.spark.source.GpuSparkScan;
import org.apache.iceberg.types.Types;
import org.apache.iceberg.util.PartitionUtil;
import org.apache.spark.sql.connector.read.Scan;

import java.io.IOException;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.function.Function;
import java.util.function.IntPredicate;

/** Iceberg 1.9.x shim: uses {@code SparkUtil::internalToSpark}. */
public class ShimUtilsImpl extends Iceberg19PlusShimUtils {
    private static final ParquetUnshader PARQUET_UNSHADER = new ParquetUnshaderImpl();

    @Override
    public ParquetUnshader getParquetUnshader() {
        return PARQUET_UNSHADER;
    }

    @Override
    public int formatVersion(Table table) {
        return TableUtil.formatVersion(table);
    }

    @Override
    public String locationOf(ContentFile<?> f) {
        return f.location();
    }

    @Override
    public IcebergDeletionVector readDeletionVector(
            DeleteFile deleteFile, RapidsInputFile inputFile, boolean validateCrc)
            throws IOException {
        return IcebergDeletionVector.read(
                inputFile, deleteFile.contentOffset(), deleteFile.contentSizeInBytes(),
                deleteFile.recordCount(), validateCrc);
    }

    @Override
    public Map<Integer, ?> constantsMap(FileScanTask task, Schema readSchema, Table table) {
        if (readSchema.findField(MetadataColumns.PARTITION_COLUMN_ID) != null) {
            Types.StructType partitionType = Partitioning.partitionType(table);
            return PartitionUtil.constantsMap(task,
                    partitionType,
                    SparkUtil::internalToSpark);
        } else {
            return PartitionUtil.constantsMap(task,
                    SparkUtil::internalToSpark);
        }
    }

    @Override
    public Map<String, Map<String, String>> storageCredentialOverlays(FileIO fileIO) {
        if (!(fileIO instanceof SupportsStorageCredentials)) {
            return Collections.emptyMap();
        }
        Map<String, Map<String, String>> result = new HashMap<>();
        for (StorageCredential sc : ((SupportsStorageCredentials) fileIO).credentials()) {
            result.put(sc.prefix(), sc.config());
        }
        return result;
    }

    // openParquetReader: inherits the no-cache default from IcebergShimUtils. The shaded
    // ParquetFileReader in 1.9.x has no public API to inject pre-parsed footer metadata,
    // so file-cache routing is not possible here.

    @Override
    public IntPredicate rowGroupFilter(
            ParquetFileReader reader, IcebergInputFile inputFile, ParquetReadOptions options,
            Schema requiredSchema, MessageType fileSchema, Expression filter,
            boolean caseSensitive, GpuMetric dictFilterTime) {
        Function<BlockMetaData, DictionaryPageReadStore> dictionaries =
                GpuParquetDictionaryPageReadStore.factory(inputFile, options,
                        ParquetReadUtils.filterColumns(
                                requiredSchema, fileSchema, filter, caseSensitive));
        return ParquetReadUtils.rowGroupFilter(reader.getRowGroups(), requiredSchema, fileSchema,
                filter, caseSensitive, dictFilterTime, (block, dictionary) -> {
                    try (DictionaryPageReadStore store = dictionaries.apply(block)) {
                        return dictionary.shouldRead(fileSchema, block, store);
                    }
                }, reader::getBloomFilterDataReader);
    }

    @Override
    public GpuSparkScan newCopyOnWriteScan(
            Scan cpuScan,
            RapidsConf rapidsConf,
            boolean queryUsesInputFile) {
        return GpuSparkCopyOnWriteV1Scan.create(cpuScan, rapidsConf, queryUsesInputFile);
    }
}
