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

package com.nvidia.spark.rapids.parquet

import com.nvidia.spark.rapids.ScalableTaskCompletion.onTaskCompletion
import org.apache.commons.io.output.ByteArrayOutputStream
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.mapreduce.RecordWriter
import org.apache.parquet.column.ParquetProperties
import org.apache.parquet.hadoop.{ParquetOutputFormat, ParquetWriter}
import org.apache.parquet.hadoop.ParquetFileWriter.Mode
import org.apache.parquet.hadoop.api.WriteSupport
import org.apache.parquet.hadoop.metadata.CompressionCodecName
import org.apache.parquet.io.{DelegatingPositionOutputStream, OutputFile, PositionOutputStream}
import org.apache.parquet.io.api.{Binary, RecordConsumer}

import org.apache.spark.TaskContext
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.execution.datasources.parquet.ParquetWriteSupport
import org.apache.spark.sql.vectorized.ColumnarBatch

private object ByteArrayOutputFile {
  val BLOCK_SIZE: Int = 32 * 1024 * 1024 // 32M
}

private class ByteArrayOutputFile(stream: ByteArrayOutputStream) extends OutputFile {
  override def create(blockSizeHint: Long): PositionOutputStream = {
    new DelegatingPositionOutputStream(stream) {
      var pos = 0

      override def getPos: Long = pos

      override def write(b: Int): Unit = {
        super.write(b)
        pos += 1
      }

      override def write(b: Array[Byte]): Unit = {
        super.write(b)
        pos += b.length
      }

      override def write(b: Array[Byte], off: Int, len: Int): Unit = {
        super.write(b, off, len)
        pos += len
      }
    }
  }

  override def createOrOverwrite(blockSizeHint: Long): PositionOutputStream =
    throw new UnsupportedOperationException("Don't need to overwrite")

  override def supportsBlockSize(): Boolean = true

  override def defaultBlockSize(): Long = ByteArrayOutputFile.BLOCK_SIZE
}

/**
 * Spark wants the producer to close the batch. We have a listener in this iterator that will close
 * the batch after the task is completed
 */
private case class CloseableColumnBatchIterator(iter: Iterator[ColumnarBatch]) extends
    Iterator[ColumnarBatch] {
  var cb: ColumnarBatch = _

  private def closeCurrentBatch(): Unit = {
    if (cb != null) {
      cb.close()
      cb = null
    }
  }

  // Don't install the callback if in a unit test
  Option(TaskContext.get()).foreach { tc =>
    onTaskCompletion(tc) {
      closeCurrentBatch()
    }
  }

  override def hasNext: Boolean = iter.hasNext

  override def next(): ColumnarBatch = {
    closeCurrentBatch()
    cb = iter.next()
    cb
  }
}

/** A record writer that exposes Parquet's buffered data size without inspecting row values. */
private[rapids] abstract class SizedParquetRecordWriter
    extends RecordWriter[Void, InternalRow] with AutoCloseable {
  def getDataSize: Long
  def getWrittenValueBytes: Long
  override def close(): Unit = close(null)
}

/**
 * Similar to ParquetFileFormat, using the public ParquetWriter size-accounting API.
 * The cache record target bounds each writer's lifetime, rather than the Hadoop record writer's
 * shared MemoryManager. The size is encoded buffered data, not a strict heap or file-size cap.
 */
private[rapids] class ParquetOutputFileFormat {
  /**
   * Count payload lengths during the existing write traversal, without inspecting rows again.
   * Binary.length does not copy its payload. This also covers nested and transformed values,
   * whose size cannot be obtained cheaply from a GenericInternalRow or ColumnarBatchRow.
   */
  private class CountingWriteSupport extends ParquetWriteSupport {
    var writtenValueBytes: Long = 0L

    override def prepareForWrite(delegate: RecordConsumer): Unit = {
      super.prepareForWrite(new RecordConsumer {
        override def startMessage(): Unit = delegate.startMessage()
        override def endMessage(): Unit = delegate.endMessage()
        override def startField(name: String, index: Int): Unit = delegate.startField(name, index)
        override def endField(name: String, index: Int): Unit = delegate.endField(name, index)
        override def startGroup(): Unit = delegate.startGroup()
        override def endGroup(): Unit = delegate.endGroup()
        override def flush(): Unit = delegate.flush()

        override def addInteger(value: Int): Unit = {
          writtenValueBytes += 4
          delegate.addInteger(value)
        }
        override def addLong(value: Long): Unit = {
          writtenValueBytes += 8
          delegate.addLong(value)
        }
        override def addBoolean(value: Boolean): Unit = {
          writtenValueBytes += 1
          delegate.addBoolean(value)
        }
        override def addBinary(value: Binary): Unit = {
          writtenValueBytes += value.length().toLong + 4
          delegate.addBinary(value)
        }
        override def addFloat(value: Float): Unit = {
          writtenValueBytes += 4
          delegate.addFloat(value)
        }
        override def addDouble(value: Double): Unit = {
          writtenValueBytes += 8
          delegate.addDouble(value)
        }
      })
    }
  }

  private class WriterBuilder(output: OutputFile, support: CountingWriteSupport)
      extends ParquetWriter.Builder[InternalRow, WriterBuilder](output) {
    override protected def self(): WriterBuilder = this

    override protected def getWriteSupport(conf: Configuration): WriteSupport[InternalRow] =
      support.asInstanceOf[WriteSupport[InternalRow]]
  }

  def getRecordWriter(output: OutputFile, conf: Configuration): SizedParquetRecordWriter = {
    import ParquetOutputFormat._

    val support = new CountingWriteSupport
    val writer = new WriterBuilder(output, support).withConf(conf)
      .withWriteMode(Mode.CREATE)
      .withRowGroupSize(getLongBlockSize(conf))
      .withPageSize(getPageSize(conf))
      .withDictionaryPageSize(getDictionaryPageSize(conf))
      .withDictionaryEncoding(getEnableDictionary(conf))
      .withValidation(getValidation(conf))
      .withWriterVersion(ParquetProperties.WriterVersion.fromString(
        conf.get(WRITER_VERSION, ParquetProperties.WriterVersion.PARQUET_1_0.toString)))
      .withMaxPaddingSize(conf.getInt(MAX_PADDING_BYTES, ParquetWriter.MAX_PADDING_SIZE_DEFAULT))
      .withCompressionCodec(CompressionCodecName.UNCOMPRESSED)
      .build()

    new SizedParquetRecordWriter {
      override def getDataSize: Long = writer.getDataSize
      override def getWrittenValueBytes: Long = support.writtenValueBytes
      override def write(key: Void, row: InternalRow): Unit = writer.write(row)
      override def close(context: org.apache.hadoop.mapreduce.TaskAttemptContext): Unit =
        writer.close()
    }
  }
}
