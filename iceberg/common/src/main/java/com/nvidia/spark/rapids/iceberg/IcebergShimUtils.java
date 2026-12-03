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

package com.nvidia.spark.rapids.iceberg;

import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.NoopMetric$;
import com.nvidia.spark.rapids.RapidsConf;
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile;
import com.nvidia.spark.rapids.iceberg.parquet.BaseActionBuildingVisitor;
import com.nvidia.spark.rapids.iceberg.parquet.ColumnAction;
import com.nvidia.spark.rapids.iceberg.parquet.ParquetReadUtils;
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
import org.apache.iceberg.parquet.GpuParquetIO;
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
import scala.Option;

import java.io.IOException;
import java.io.Serializable;
import java.util.Map;
import java.util.function.IntPredicate;

/**
 * Version-specific Iceberg API adapter.
 *
 * <p>Iceberg has breaking API changes across major versions (1.6.x, 1.9.x, 1.10.x).
 * Each version provides a {@code ShimUtilsImpl} in its own sub-package that implements
 * this interface. The correct implementation is selected at runtime by
 * {@link ShimUtils} based on the detected Iceberg version.
 */
public interface IcebergShimUtils {
    /**
     * Returns the converter for shaded Parquet schemas and footer metadata.
     * Implementations override only conversions specific to the selected library versions.
     */
    ParquetUnshader getParquetUnshader();

    /** Returns the Iceberg table format version from the table's current metadata. */
    int formatVersion(Table table);

    /** Returns whether this field has an Iceberg v3 initial default. */
    default boolean hasInitialDefault(Types.NestedField field) {
        return false;
    }

    /** Converts an Iceberg v3 initial default to Spark's internal value representation. */
    default Object initialDefaultToSpark(Types.NestedField field) {
        throw new UnsupportedOperationException("Iceberg initial defaults are not supported");
    }

    /** Returns whether this field has an Iceberg v3 write default. */
    default boolean hasWriteDefault(Types.NestedField field) {
        return false;
    }

    /** Creates an accessor for defaults present in the data writer schema. */
    default IcebergDefaultAccessor newDefaultAccessor() {
        return (field, sparkField) -> sparkField;
    }

    /**
     * Prunes a Parquet schema while preserving the validity of default-only containers.
     *
     * <p>Runtimes before Iceberg 1.12 need the compatibility projection. A later shim can
     * override this method when its native projection preserves the required physical leaves.
     */
    default MessageType pruneColumns(
            MessageType fileSchema, Schema requiredSchema, boolean useFallbackIds) {
        return ParquetReadUtils.pruneColumns(fileSchema, requiredSchema, useFallbackIds);
    }

    /**
     * Creates a filter over row-group indexes, borrowing the reader for the predicate's lifetime.
     *
     * <p>Runtimes before Iceberg 1.12 need to retain groups when a filter references a missing
     * field with an initial default. Later shims can use their default-aware native filters.
     */
    default IntPredicate rowGroupFilter(
            ParquetFileReader reader, IcebergInputFile inputFile, ParquetReadOptions options,
            Schema requiredSchema, MessageType fileSchema, Expression filter,
            boolean caseSensitive, GpuMetric dictFilterTime, GpuMetric bloomFilterTime,
            GpuMetric bloomLoadTime) {
        return ParquetReadUtils.rowGroupFilter(reader, inputFile, options, requiredSchema,
                fileSchema, filter, caseSensitive, dictFilterTime, bloomFilterTime,
                bloomLoadTime);
    }

    default IntPredicate rowGroupFilter(
            ParquetFileReader reader, Schema requiredSchema, MessageType fileSchema,
            Expression filter, boolean caseSensitive, GpuMetric dictFilterTime) {
        return ParquetReadUtils.rowGroupFilter(
                reader, requiredSchema, fileSchema, filter, caseSensitive, dictFilterTime);
    }

    /** Iceberg 1.6 does not expose bloom lengths; read the header to find the body size. */
    default int bloomFilterLength(ColumnChunkMetaData column) {
        return -1;
    }

    /**
     * Returns the fully qualified location URI of an Iceberg {@link ContentFile},
     * e.g. {@code "s3://bucket/path/to/file.parquet"} or {@code "file:/path/to/file.parquet"}.
     * The API to obtain this differs across Iceberg versions ({@code path()} in 1.6.x,
     * {@code location()} in 1.9.x+).
     */
    String locationOf(ContentFile<?> f);

    /** Returns whether a positional delete is an Iceberg Puffin deletion vector. */
    boolean isDeletionVector(DeleteFile deleteFile);

    /** Returns whether a resolved delete-file format writes Puffin deletion vectors. */
    boolean isPuffinFormat(FileFormat fileFormat);

    /**
     * Returns delete files that Iceberg requires a deletion-vector write to replace.
     *
     * @return an opaque handle, or {@code null} when there are no existing deletes to rewrite
     */
    RewritableDeletes broadcastRewritableDeletes(
            DeltaBatchWrite write);

    /**
     * Opaque, serializable handle for version-specific rewritable-delete state.
     *
     * <p>The underlying broadcast value uses Iceberg's {@code DeleteFileSet}, which is absent
     * from Iceberg 1.6. Iceberg 1.9 and later share an implementation outside the common module
     * so this interface does not expose an API that is unavailable in older Iceberg versions.
     */
    interface RewritableDeletes extends Serializable {}

    /**
     * Creates Iceberg's version-specific deletion-vector writer.
     *
     * @param rewritableDeletes existing deletes to merge and replace, or {@code null} when the
     *                          data file has no existing deletes
     */
    PartitioningWriter<PositionDelete<InternalRow>, DeleteWriteResult>
            newDeletionVectorWriter(
                    Table table, OutputFileFactory fileFactory,
                    RewritableDeletes rewritableDeletes);

    /** Combines data and delete results, including rewritten deletes when supported. */
    WriteResult positionDeltaWriteResult(
            DataWriteResult dataResult, DeleteWriteResult deleteResult);

    /** Populates a reusable position-delete record across Iceberg API versions. */
    void setPositionDelete(
            PositionDelete<InternalRow> delete, CharSequence path, long position);

    /**
     * Reads exactly the recorded deletion-vector byte range and returns its compressed bitmap.
     *
     * <p>This is version-dispatched because Iceberg 1.6 does not expose the Puffin file format or
     * deletion-vector manifest fields, and its {@code PositionDeleteIndex} lacks the decode and
     * iteration APIs available in later releases.
     */
    IcebergDeletionVector readDeletionVector(
            DeleteFile deleteFile, RapidsInputFile inputFile, boolean validateCrc)
            throws IOException;

    /**
     * Builds the constants map for a file scan task. Constants include partition values,
     * metadata columns, and any other fields that are constant for the entire scan task.
     *
     * @return a map where keys are Iceberg field IDs from the read schema, and values are
     *         the corresponding constant values converted to Spark's internal representation.
     *         The value type is a wildcard because the actual types vary per field (e.g.
     *         {@code UTF8String}, {@code Long}, {@code Integer}) depending on the Iceberg
     *         type-to-Spark type conversion, which differs across Iceberg versions.
     */
    Map<Integer, ?> constantsMap(FileScanTask task, Schema readSchema, Table table);

    /**
     * Returns the per-prefix credential overlays from a {@link FileIO} that implements
     * Iceberg's {@code SupportsStorageCredentials} interface (1.7+). Each entry is a
     * storage prefix (e.g. {@code "s3://bucket/path/"}) → property overlay map (the
     * vended credentials Iceberg's REST catalog merges into the base FileIO properties
     * for clients targeting that prefix).
     *
     * <p>1.6.x predates {@code SupportsStorageCredentials} entirely and returns an empty
     * map. Keeping this resolution behind the shim lets {@code iceberg/common} compile
     * against 1.6.x without hard-referencing the missing interface.
     */
    Map<String, Map<String, String>> storageCredentialOverlays(FileIO fileIO);

    /**
     * Open a shaded {@link ParquetFileReader} for an iceberg {@link IcebergInputFile}.
     *
     * <p>The default impl opens via
     * {@code ParquetFileReader.open(InputFile, ParquetReadOptions)} without footer caching
     * and bumps the footer-miss counter on every call so dashboards see non-zero activity
     * instead of silently interpreting "all zeros" as "everything was cached". This default
     * is used by 1.6.x / 1.9.x whose shaded {@code ParquetFileReader} has no public API to
     * inject pre-parsed footer metadata. 1.10.x overrides this to route through
     * {@code FileCache} via the 4-arg
     * {@code (InputFile, ParquetMetadata, ParquetReadOptions, SeekableInputStream)}
     * constructor.
     */
    default ParquetFileReader openParquetReader(
            IcebergInputFile inputFile,
            Path filePath,
            ParquetReadOptions options,
            scala.collection.immutable.Map<String, GpuMetric> metrics) throws IOException {
        Option<GpuMetric> opt = metrics.get(GpuMetric.FILECACHE_FOOTER_MISSES());
        GpuMetric missCounter = opt.isDefined() ? opt.get() : NoopMetric$.MODULE$;
        missCounter.$plus$eq(1L);
        return ParquetFileReader.open(GpuParquetIO.file(inputFile.getDelegate()), options);
    }

    /**
     * Constructs the version-appropriate {@code GpuSparkCopyOnWriteScan} subclass.
     *
     * <p>Iceberg 1.6.x, 1.9.x, and 1.10.x have {@code SparkCopyOnWriteScan}
     * implementing {@code SupportsRuntimeFiltering} with {@code filter(Filter[])};
     * Iceberg 1.11.x switched to {@code SupportsRuntimeV2Filtering} with
     * {@code filter(Predicate[])}. The concrete class therefore differs per Iceberg
     * version and is constructed here rather than directly in common code.
     */
    GpuSparkScan newCopyOnWriteScan(
            Scan cpuScan,
            RapidsConf rapidsConf,
            boolean queryUsesInputFile);

    /**
     * Creates the visitor used to reconcile requested and file schemas.
     * The common visitor avoids Variant APIs absent from Iceberg 1.6.x;
     * Variant-enabled shims supply the additional callback.
     */
    default SchemaWithPartnerVisitor<Type, ColumnAction> newActionBuildingVisitor(
            Map<Integer, ?> idToConstant) {
        return new BaseActionBuildingVisitor(idToConstant);
    }
}
