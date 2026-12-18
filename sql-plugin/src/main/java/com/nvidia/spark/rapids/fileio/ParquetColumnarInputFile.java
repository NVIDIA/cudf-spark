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

package com.nvidia.spark.rapids.fileio;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Collections;
import java.util.Objects;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.HostAlloc$;
import com.nvidia.spark.rapids.NvtxRegistry$;
import com.nvidia.spark.rapids.PerfIOConf$;
import com.nvidia.spark.rapids.RapidsConf$;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange;
import com.nvidia.spark.rapids.parquet.HMBInputFile;
import org.apache.hadoop.fs.Path;
import org.apache.parquet.format.converter.ParquetMetadataConverter;
import org.apache.parquet.format.converter.ParquetMetadataConverter.MetadataFilter;
import org.apache.parquet.hadoop.ParquetFileReader;
import org.apache.parquet.hadoop.ParquetFileWriter;
import org.apache.parquet.hadoop.metadata.ParquetMetadata;
import org.apache.spark.SparkConf;
import org.apache.spark.SparkEnv;
import scala.collection.immutable.Map;

/** Uncached {@code ColumnarInputFile} for Spark Parquet files. */
public class ParquetColumnarInputFile extends BaseColumnarInputFile<ParquetMetadata> {

  public static final int FOOTER_LENGTH_SIZE = Integer.BYTES;
  private static final byte[] PARQUET_MAGIC_ENCRYPTED = "PARE".getBytes(StandardCharsets.US_ASCII);
  private static volatile long cachedFooterPrefetchBytes = -1L;

  private final Path filePath;
  private final MetadataFilter metadataFilter;

  public ParquetColumnarInputFile(
      RapidsInputFile inputFile,
      Path filePath,
      Map<String, GpuMetric> metrics) {
    this(inputFile, filePath, ParquetMetadataConverter.NO_FILTER, metrics);
  }

  public ParquetColumnarInputFile(
      RapidsInputFile inputFile,
      Path filePath,
      MetadataFilter metadataFilter,
      Map<String, GpuMetric> metrics) {
    super(inputFile, metrics);
    this.filePath = Objects.requireNonNull(filePath, "filePath can't be null");
    this.metadataFilter = Objects.requireNonNull(metadataFilter, "metadataFilter can't be null");
  }

  @Override
  public HostMemoryBuffer readFooterBuffer() throws IOException {
    return readFooterBufferFromInputFile(inputFile, filePath);
  }

  @Override
  @SuppressWarnings("deprecation")
  public ParquetMetadata parseFooter(HostMemoryBuffer footerBuffer) throws IOException {
    NvtxRegistry$.MODULE$.PARQUET_READ_FOOTER().push();
    try {
      return ParquetFileReader.readFooter(new HMBInputFile(footerBuffer), metadataFilter);
    } finally {
      NvtxRegistry$.MODULE$.PARQUET_READ_FOOTER().pop();
    }
  }

  public static void verifyParquetMagic(Path filePath, byte[] magic) {
    if (!Arrays.equals(ParquetFileWriter.MAGIC, magic)) {
      if (Arrays.equals(PARQUET_MAGIC_ENCRYPTED, magic)) {
        throw new RuntimeException("The GPU does not support reading encrypted Parquet files. " +
            "To read encrypted or columnar encrypted files, disable the GPU Parquet reader via " +
            RapidsConf$.MODULE$.ENABLE_PARQUET_READ().key() + ".");
      } else {
        throw new RuntimeException(filePath + " is not a Parquet file. Expected magic number " +
            "at tail " + Arrays.toString(ParquetFileWriter.MAGIC) +
            " but found " + Arrays.toString(magic));
      }
    }
  }

  public static long footerIndex(
      Path filePath,
      long fileLen,
      int footerLength,
      int footerLengthSize) {
    long footerLengthIndex = fileLen - footerLengthSize - ParquetFileWriter.MAGIC.length;
    long idx = footerLengthIndex - footerLength;
    if (idx < ParquetFileWriter.MAGIC.length || idx >= footerLengthIndex) {
      throw new RuntimeException("corrupted file " + filePath +
          ": the footer index is not within the file: " + idx);
    }
    return idx;
  }

  /**
   * Reads the Parquet footer bytes directly from a {@code RapidsInputFile} into a framed
   * {@code MAGIC + footer + footerLen + MAGIC} buffer.
   */
  public static HostMemoryBuffer readFooterBufferFromInputFile(
      RapidsInputFile inputFile,
      Path filePath) throws IOException {
    return readFooterBufferFromInputFile(inputFile, filePath, footerPrefetchBytes());
  }

  private static long footerPrefetchBytes() {
    long size = cachedFooterPrefetchBytes;
    if (size < 0L) {
      SparkEnv env = SparkEnv.get();
      SparkConf conf = env != null ? env.conf() : new SparkConf(false);
      size = ((Long) PerfIOConf$.MODULE$.S3PERF_SUFFIX_PREFETCH_SIZE().get(conf)).longValue();
      cachedFooterPrefetchBytes = size;
    }
    return size;
  }

  public static HostMemoryBuffer readFooterBufferFromInputFile(
      RapidsInputFile inputFile,
      Path filePath,
      long footerPrefetchSize) throws IOException {
    NvtxRegistry$.MODULE$.PARQUET_READ_FOOTER_BYTES().push();
    try {
      long fileLen = inputFile.getLength();
      int magicLen = ParquetFileWriter.MAGIC.length;
      long minLen = magicLen + FOOTER_LENGTH_SIZE + magicLen;
      if (fileLen < minLen) {
        throw new RuntimeException(
            filePath + " is not a Parquet file (too small length: " + fileLen + ")");
      }
      int trailerLen = FOOTER_LENGTH_SIZE + magicLen;
      long prefetchSize = Math.min(fileLen, Math.max(footerPrefetchSize, (long) trailerLen));
      try (HostMemoryBuffer tailBuf = HostAlloc$.MODULE$.alloc(prefetchSize, false)) {
        inputFile.readTail(prefetchSize, tailBuf);
        ByteBuffer view = tailBuf.asByteBuffer(prefetchSize - trailerLen, trailerLen)
            .order(ByteOrder.LITTLE_ENDIAN);
        int footerLength = view.getInt();
        byte[] trailerMagic = new byte[magicLen];
        view.get(trailerMagic);
        verifyParquetMagic(filePath, trailerMagic);
        long idx = footerIndex(filePath, fileLen, footerLength, FOOTER_LENGTH_SIZE);
        long footerWithTrailerLen = fileLen - idx;
        HostMemoryBuffer outBuf =
            HostAlloc$.MODULE$.alloc(magicLen + footerWithTrailerLen, false);
        boolean success = false;
        try {
          outBuf.asByteBuffer(0L, magicLen).put(ParquetFileWriter.MAGIC);
          if (footerWithTrailerLen <= prefetchSize) {
            outBuf.copyFromHostBuffer(
                magicLen, tailBuf, prefetchSize - footerWithTrailerLen, footerWithTrailerLen);
          } else {
            long missingLen = footerWithTrailerLen - prefetchSize;
            inputFile.readVectored(
                outBuf, Collections.singletonList(new CopyRange(idx, missingLen, magicLen)));
            outBuf.copyFromHostBuffer(magicLen + missingLen, tailBuf, 0L, prefetchSize);
          }
          success = true;
          return outBuf;
        } finally {
          if (!success) {
            outBuf.close();
          }
        }
      }
    } finally {
      NvtxRegistry$.MODULE$.PARQUET_READ_FOOTER_BYTES().pop();
    }
  }
}
