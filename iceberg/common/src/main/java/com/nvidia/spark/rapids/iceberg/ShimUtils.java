/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

package com.nvidia.spark.rapids.iceberg;

import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.RapidsConf;
import com.nvidia.spark.rapids.ShimLoader;
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile;
import com.nvidia.spark.rapids.iceberg.parquet.ColumnAction;
import com.nvidia.spark.rapids.iceberg.parquet.converter.ParquetUnshader;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;

import org.apache.hadoop.fs.Path;
import org.apache.iceberg.ContentFile;
import org.apache.iceberg.DeleteFile;
import org.apache.iceberg.FileFormat;
import org.apache.iceberg.FileScanTask;
import org.apache.iceberg.Schema;
import org.apache.iceberg.Table;
import org.apache.iceberg.deletes.PositionDelete;
import org.apache.iceberg.expressions.Expression;
import org.apache.iceberg.io.DataWriteResult;
import org.apache.iceberg.io.DeleteWriteResult;
import org.apache.iceberg.io.FileIO;
import org.apache.iceberg.io.OutputFileFactory;
import org.apache.iceberg.io.PartitioningWriter;
import org.apache.iceberg.io.WriteResult;
import org.apache.iceberg.schema.SchemaWithPartnerVisitor;
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileReader;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.schema.MessageType;
import org.apache.iceberg.spark.source.GpuSparkScan;
import org.apache.iceberg.types.Type;
import org.apache.iceberg.types.Types;
import org.apache.spark.sql.catalyst.InternalRow;
import org.apache.spark.sql.connector.read.Scan;
import org.apache.spark.sql.connector.write.DeltaBatchWrite;

import java.io.IOException;
import java.util.Map;
import java.util.function.IntPredicate;

/**
 * Dispatches to the correct version-specific Iceberg shim utilities based on the
 * Spark version and the iceberg-spark-runtime jar detected at runtime.
 *
 * <p>Version detection is centralized in {@link IcebergProvider#shimPackage()}.
 */
public class ShimUtils {
    // Reserved field IDs defined by the Iceberg specification. Older Iceberg runtimes do not
    // expose the corresponding MetadataColumns fields, so keep the stable IDs in common code.
    private static final int ROW_ID_FIELD_ID = 2147483540;
    private static final int LAST_UPDATED_SEQUENCE_NUMBER_FIELD_ID = 2147483539;

    private static final IcebergShimUtils IMPL = loadImpl();

    private static IcebergShimUtils loadImpl() {
        String implClass = IcebergProvider.shimPackage() + ".ShimUtilsImpl";
        try {
            return (IcebergShimUtils) ShimLoader.getShimClassLoader()
                    .loadClass(implClass).getConstructor().newInstance();
        } catch (Exception | LinkageError e) {
            throw new RuntimeException("Failed to load Iceberg ShimUtils: " + implClass, e);
        }
    }

    public static String locationOf(ContentFile<?> f) {
        return IMPL.locationOf(f);
    }

    public static ParquetUnshader getParquetUnshader() {
        return IMPL.getParquetUnshader();
    }

    /** Retains the schema conversion entry point used by dependent readers. */
    public static org.apache.parquet.schema.MessageType unshadeParquetSchema(MessageType schema) {
        return getParquetUnshader().unshade(schema);
    }

    public static int formatVersion(Table table) {
        return IMPL.formatVersion(table);
    }

    public static boolean hasInitialDefault(Types.NestedField field) {
        return IMPL.hasInitialDefault(field);
    }

    public static Object initialDefaultToSpark(Types.NestedField field) {
        return IMPL.initialDefaultToSpark(field);
    }

    public static MessageType pruneColumns(
            MessageType fileSchema, Schema requiredSchema, boolean useFallbackIds) {
        return IMPL.pruneColumns(fileSchema, requiredSchema, useFallbackIds);
    }

    public static IntPredicate rowGroupFilter(
            ParquetFileReader reader, IcebergInputFile inputFile, ParquetReadOptions options,
            Schema requiredSchema, MessageType fileSchema, Expression filter,
            boolean caseSensitive, GpuMetric dictFilterTime, GpuMetric bloomFilterTime,
            GpuMetric bloomLoadTime) {
        return IMPL.rowGroupFilter(reader, inputFile, options, requiredSchema, fileSchema,
                filter, caseSensitive, dictFilterTime, bloomFilterTime, bloomLoadTime);
    }

    public static IntPredicate rowGroupFilter(
            ParquetFileReader reader, Schema requiredSchema, MessageType fileSchema,
            Expression filter, boolean caseSensitive, GpuMetric dictFilterTime) {
        return IMPL.rowGroupFilter(reader, requiredSchema, fileSchema, filter, caseSensitive, dictFilterTime);
    }

    public static int bloomFilterLength(ColumnChunkMetaData column) {
        return IMPL.bloomFilterLength(column);
    }

    public static boolean hasWriteDefault(Types.NestedField field) {
        return IMPL.hasWriteDefault(field);
    }

    public static IcebergDefaultAccessor newDefaultAccessor() {
        return IMPL.newDefaultAccessor();
    }

    public static int rowIdFieldId() {
        return ROW_ID_FIELD_ID;
    }

    public static int lastUpdatedSequenceNumberFieldId() {
        return LAST_UPDATED_SEQUENCE_NUMBER_FIELD_ID;
    }

    public static boolean isDeletionVector(DeleteFile deleteFile) {
        return IMPL.isDeletionVector(deleteFile);
    }

    public static boolean isPuffinFormat(FileFormat fileFormat) {
        return IMPL.isPuffinFormat(fileFormat);
    }

    public static IcebergShimUtils.RewritableDeletes broadcastRewritableDeletes(
            DeltaBatchWrite write) {
        return IMPL.broadcastRewritableDeletes(write);
    }

    public static PartitioningWriter<PositionDelete<InternalRow>, DeleteWriteResult>
            newDeletionVectorWriter(
                    Table table, OutputFileFactory fileFactory,
                    IcebergShimUtils.RewritableDeletes rewritableDeletes) {
        return IMPL.newDeletionVectorWriter(table, fileFactory, rewritableDeletes);
    }

    public static WriteResult positionDeltaWriteResult(
            DataWriteResult dataResult, DeleteWriteResult deleteResult) {
        return IMPL.positionDeltaWriteResult(dataResult, deleteResult);
    }

    public static void setPositionDelete(
            PositionDelete<InternalRow> delete, CharSequence path, long position) {
        IMPL.setPositionDelete(delete, path, position);
    }

    public static IcebergDeletionVector readDeletionVector(DeleteFile deleteFile,
                                                             RapidsInputFile inputFile,
                                                             boolean validateCrc)
            throws IOException {
        return IMPL.readDeletionVector(deleteFile, inputFile, validateCrc);
    }

    public static Map<Integer, ?> constantsMap(FileScanTask task, Schema readSchema,
                                                    Table table) {
        return IMPL.constantsMap(task, readSchema, table);
    }

    public static Map<String, Map<String, String>> storageCredentialOverlays(FileIO fileIO) {
        return IMPL.storageCredentialOverlays(fileIO);
    }

    public static ParquetFileReader openParquetReader(
            IcebergInputFile inputFile,
            Path filePath,
            ParquetReadOptions options,
            scala.collection.immutable.Map<String, GpuMetric> metrics) throws IOException {
        return IMPL.openParquetReader(inputFile, filePath, options, metrics);
    }

    public static GpuSparkScan newCopyOnWriteScan(
            Scan cpuScan,
            RapidsConf rapidsConf,
            boolean queryUsesInputFile) {
        return IMPL.newCopyOnWriteScan(cpuScan, rapidsConf, queryUsesInputFile);
    }

    public static SchemaWithPartnerVisitor<Type, ColumnAction> newActionBuildingVisitor(
            Map<Integer, ?> idToConstant) {
        return IMPL.newActionBuildingVisitor(idToConstant);
    }
}
